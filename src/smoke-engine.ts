/**
 * Full 2D Eulerian Navier-Stokes pointer fluid smoke engine (lazy desktop chunk).
 *
 * Clones the WebGL2 / WebGL1 half-float fluid simulation from iammaddog.ru with
 * hardened vorticity confinement, capsule-SDF splatting, decoupled sim/dye FBO
 * resolutions, frame-rate-independent dissipation, parallel shader linking,
 * context-mode-safe canvas replacement across fallbacks, and an offscreen-sprite
 * Canvas2D fallback. Suspends rAF and hides the compositor layer automatically
 * when idle, hidden, blurred, overlaid, or disabled by user preferences.
 */
import type { PointerSample } from './smoke';
import { log, logError } from './logger';

type GLContext = WebGLRenderingContext | WebGL2RenderingContext;
type RGB = [number, number, number];

// -------------------------------------------------- iammaddog.ru params ---
const SIM_RESOLUTION = 256;
const DYE_RESOLUTION = 1024;
const DENSITY_DISSIPATION = 0.98;
const VELOCITY_DISSIPATION = 0.99;
const PRESSURE_DISSIPATION = 0.8;
const PRESSURE_ITERATIONS = 25;
const CURL_STRENGTH = 30;
const SPLAT_RADIUS = 0.002;
const MAX_DT = 1 / 60;
const VELOCITY_UV_FORCE = 20;
const MAX_SPLAT_VELOCITY = 600;
const DYE_SCALE = 0.3;
const COLOR_CYCLE_MOVES = 25;
const IDLE_TIMEOUT_SEC = 6.5;
const RESIZE_DEBOUNCE_MS = 100;
const MAX_SPLAT_QUEUE = 16;
const MIN_MOVE_DIST_SQ = 0.25;
const FALLBACK_MAX_PUFFS = 32;
const FALLBACK_SPRITE_SIZE = 64;

// ---------------------------------------------------- GLSL ES 1.00 --------
const FRAG_HEADER = `#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
precision highp sampler2D;
#else
precision mediump float;
precision mediump sampler2D;
#endif
`;

const BASE_VERT = `precision highp float;
attribute vec2 aPosition;
varying vec2 vUv;
varying vec2 vL;
varying vec2 vR;
varying vec2 vT;
varying vec2 vB;
uniform vec2 texelSize;
void main(){
vUv=aPosition*0.5+0.5;
vL=vUv-vec2(texelSize.x,0.0);
vR=vUv+vec2(texelSize.x,0.0);
vT=vUv+vec2(0.0,texelSize.y);
vB=vUv-vec2(0.0,texelSize.y);
gl_Position=vec4(aPosition,0.0,1.0);
}`;

const BILERP_HELPER = `vec4 bilerp(in sampler2D sam,in vec2 uv,in vec2 tsize){
vec2 st=uv/tsize-0.5;
vec2 iuv=floor(st);
vec2 fuv=fract(st);
vec4 a=texture2D(sam,(iuv+vec2(0.5,0.5))*tsize);
vec4 b=texture2D(sam,(iuv+vec2(1.5,0.5))*tsize);
vec4 c=texture2D(sam,(iuv+vec2(0.5,1.5))*tsize);
vec4 d=texture2D(sam,(iuv+vec2(1.5,1.5))*tsize);
return mix(mix(a,b,fuv.x),mix(c,d,fuv.x),fuv.y);
}`;

const CLEAR_FRAG = `${FRAG_HEADER}varying vec2 vUv;
uniform sampler2D uTexture;
uniform float value;
void main(){
gl_FragColor=value*texture2D(uTexture,vUv);
}`;

const DISPLAY_BODY = `float m=max(c.r,max(c.g,c.b));
c/=1.0+0.35*m;
float ign=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(0.06711056,0.00583715))));
c+=step(0.0005,m)*((ign-0.5)/255.0);
gl_FragColor=vec4(max(c,0.0),1.0);`;

const DISPLAY_FRAG = `${FRAG_HEADER}varying vec2 vUv;
uniform sampler2D uTexture;
void main(){
vec3 c=texture2D(uTexture,vUv).rgb;
${DISPLAY_BODY}
}`;

const DISPLAY_BILERP_FRAG = `${FRAG_HEADER}varying vec2 vUv;
uniform sampler2D uTexture;
uniform vec2 texelSize;
${BILERP_HELPER}
void main(){
vec3 c=bilerp(uTexture,vUv,texelSize).rgb;
${DISPLAY_BODY}
}`;

const SPLAT_FRAG = `${FRAG_HEADER}varying vec2 vUv;
uniform sampler2D uTarget;
uniform float aspectRatio;
uniform vec3 color;
uniform vec2 pointA;
uniform vec2 pointB;
uniform float radius;
void main(){
vec2 p=vUv-pointA;
vec2 ab=pointB-pointA;
p.x*=aspectRatio;
ab.x*=aspectRatio;
float abLenSq=dot(ab,ab);
float t=abLenSq>1e-8?clamp(dot(p,ab)/abLenSq,0.0,1.0):0.0;
vec2 d=p-ab*t;
vec3 splat=exp(-dot(d,d)/radius)*color;
vec3 base=texture2D(uTarget,vUv).xyz;
gl_FragColor=vec4(clamp(base+splat,-1000.0,1000.0),1.0);
}`;

const ADVECTION_FRAG = `${FRAG_HEADER}varying vec2 vUv;
uniform sampler2D uVelocity;
uniform sampler2D uSource;
uniform vec2 texelSize;
uniform float dt;
uniform float dissipation;
void main(){
vec2 coord=vUv-dt*texture2D(uVelocity,vUv).xy*texelSize;
gl_FragColor=dissipation*texture2D(uSource,coord);
gl_FragColor.a=1.0;
}`;

const ADVECTION_BILERP_FRAG = `${FRAG_HEADER}varying vec2 vUv;
uniform sampler2D uVelocity;
uniform sampler2D uSource;
uniform vec2 texelSize;
uniform vec2 dyeTexelSize;
uniform float dt;
uniform float dissipation;
${BILERP_HELPER}
void main(){
vec2 coord=vUv-dt*bilerp(uVelocity,vUv,texelSize).xy*texelSize;
gl_FragColor=dissipation*bilerp(uSource,coord,dyeTexelSize);
gl_FragColor.a=1.0;
}`;

const DIVERGENCE_FRAG = `${FRAG_HEADER}varying vec2 vUv;
varying vec2 vL;
varying vec2 vR;
varying vec2 vT;
varying vec2 vB;
uniform sampler2D uVelocity;
vec2 sampleVelocity(in vec2 uv){
vec2 m=vec2(1.0,1.0);
if(uv.x<0.0){uv.x=0.0;m.x=-1.0;}
if(uv.x>1.0){uv.x=1.0;m.x=-1.0;}
if(uv.y<0.0){uv.y=0.0;m.y=-1.0;}
if(uv.y>1.0){uv.y=1.0;m.y=-1.0;}
return m*texture2D(uVelocity,uv).xy;
}
void main(){
float L=sampleVelocity(vL).x;
float R=sampleVelocity(vR).x;
float T=sampleVelocity(vT).y;
float B=sampleVelocity(vB).y;
float div=0.5*(R-L+T-B);
gl_FragColor=vec4(div,0.0,0.0,1.0);
}`;

const CURL_FRAG = `${FRAG_HEADER}varying vec2 vUv;
varying vec2 vL;
varying vec2 vR;
varying vec2 vT;
varying vec2 vB;
uniform sampler2D uVelocity;
void main(){
float L=texture2D(uVelocity,vL).y;
float R=texture2D(uVelocity,vR).y;
float T=texture2D(uVelocity,vT).x;
float B=texture2D(uVelocity,vB).x;
float vorticity=R-L-T+B;
gl_FragColor=vec4(0.5*vorticity,0.0,0.0,1.0);
}`;

const VORTICITY_FRAG = `${FRAG_HEADER}varying vec2 vUv;
varying vec2 vL;
varying vec2 vR;
varying vec2 vT;
varying vec2 vB;
uniform sampler2D uVelocity;
uniform sampler2D uCurl;
uniform float curl;
uniform float dt;
void main(){
float L=texture2D(uCurl,vL).x;
float R=texture2D(uCurl,vR).x;
float T=texture2D(uCurl,vT).x;
float B=texture2D(uCurl,vB).x;
float C=texture2D(uCurl,vUv).x;
vec2 force=0.5*vec2(abs(T)-abs(B),abs(R)-abs(L));
force/=length(force)+0.0001;
force*=curl*C;
force.y*=-1.0;
vec2 vel=clamp(texture2D(uVelocity,vUv).xy+force*dt,-1000.0,1000.0);
gl_FragColor=vec4(vel,0.0,1.0);
}`;

const PRESSURE_FRAG = `${FRAG_HEADER}varying vec2 vUv;
varying vec2 vL;
varying vec2 vR;
varying vec2 vT;
varying vec2 vB;
uniform sampler2D uPressure;
uniform sampler2D uDivergence;
void main(){
float L=texture2D(uPressure,vL).x;
float R=texture2D(uPressure,vR).x;
float T=texture2D(uPressure,vT).x;
float B=texture2D(uPressure,vB).x;
float divergence=texture2D(uDivergence,vUv).x;
float pressure=(L+R+B+T-divergence)*0.25;
gl_FragColor=vec4(pressure,0.0,0.0,1.0);
}`;

const GRADIENT_SUBTRACT_FRAG = `${FRAG_HEADER}varying vec2 vUv;
varying vec2 vL;
varying vec2 vR;
varying vec2 vT;
varying vec2 vB;
uniform sampler2D uPressure;
uniform sampler2D uVelocity;
void main(){
float L=texture2D(uPressure,vL).x;
float R=texture2D(uPressure,vR).x;
float T=texture2D(uPressure,vT).x;
float B=texture2D(uPressure,vB).x;
vec2 velocity=texture2D(uVelocity,vUv).xy;
velocity.xy-=0.5*vec2(R-L,T-B);
gl_FragColor=vec4(velocity,0.0,1.0);
}`;

// ------------------------------------------------------------ types -------
interface TexFormat {
  internalFormat: number;
  format: number;
}

interface Dimensions {
  w: number;
  h: number;
}

interface FBOSpec {
  width: number;
  height: number;
  fmt: TexFormat;
  texType: number;
  filter: number;
  isWebGL2: boolean;
}

interface FluidGL {
  gl: GLContext;
  isWebGL2: boolean;
  formatRGBA: TexFormat;
  formatRG: TexFormat;
  formatR: TexFormat;
  texType: number;
  supportLinear: boolean;
  maxTextureSize: number;
}

interface FluidProgram {
  program: WebGLProgram;
  uniform(name: string): WebGLUniformLocation | null;
  bind(): void;
}

interface FluidPrograms {
  clear: FluidProgram;
  display: FluidProgram;
  splat: FluidProgram;
  advection: FluidProgram;
  divergence: FluidProgram;
  curl: FluidProgram;
  vorticity: FluidProgram;
  pressure: FluidProgram;
  gradientSubtract: FluidProgram;
}

interface FluidFBO {
  texture: WebGLTexture;
  fbo: WebGLFramebuffer;
  width: number;
  height: number;
  attach(unit: number): number;
}

interface FluidDoubleFBO {
  read: FluidFBO;
  write: FluidFBO;
  swap(): void;
}

interface FluidFBOs {
  simW: number;
  simH: number;
  dyeW: number;
  dyeH: number;
  density: FluidDoubleFBO;
  velocity: FluidDoubleFBO;
  divergence: FluidFBO;
  curl: FluidFBO;
  pressure: FluidDoubleFBO;
}

interface FluidBlitter {
  blit(target: WebGLFramebuffer | null): void;
  dispose(): void;
}

interface FluidWebGLState {
  canvas: HTMLCanvasElement;
  info: FluidGL;
  programs: FluidPrograms;
  blitter: FluidBlitter;
  fbos: FluidFBOs | null;
  viewW: number;
  viewH: number;
  idleSeconds: number;
}

interface SplatSegment {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  color: RGB;
}

interface FluidPointer {
  initialized: boolean;
  x: number;
  y: number;
  moveCount: number;
  color: RGB;
  queue: SplatSegment[];
}

interface FluidBackend {
  resize(): void;
  step(dt: number, pointer: FluidPointer): boolean;
  clear(): void;
  dispose(loseContext: boolean): void;
}

interface MountedBackend {
  canvas: HTMLCanvasElement;
  backend: FluidBackend;
}

interface MediaGuards {
  fine: MediaQueryList;
  reduced: MediaQueryList;
  forced: MediaQueryList;
  contrast: MediaQueryList;
}

// ------------------------------------------------------ utility math ------
function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function randomFluidColor(): RGB {
  return [Math.random() + 0.2, Math.random() + 0.2, Math.random() + 0.2];
}

function measureCanvas(canvas: HTMLCanvasElement): Dimensions {
  return {
    w: Math.round(canvas.clientWidth),
    h: Math.round(canvas.clientHeight),
  };
}

function computeAspectResolution(
  baseRes: number,
  view: Dimensions,
  maxSize: number,
): Dimensions {
  const aspect = view.w >= view.h ? view.w / view.h : view.h / view.w;
  const minDim = Math.max(1, Math.min(maxSize, Math.round(baseRes)));
  const maxDim = Math.max(1, Math.min(maxSize, Math.round(baseRes * aspect)));
  return view.w >= view.h ? { w: maxDim, h: minDim } : { w: minDim, h: maxDim };
}

function computeGridSizes(view: Dimensions, maxTexSize: number): {
  sim: Dimensions;
  dye: Dimensions;
} {
  const sim = computeAspectResolution(SIM_RESOLUTION, view, maxTexSize);
  const dyeBase = Math.min(DYE_RESOLUTION, Math.min(view.w, view.h));
  const dye = computeAspectResolution(dyeBase, view, maxTexSize);
  return {
    sim,
    dye: { w: Math.min(dye.w, view.w, maxTexSize), h: Math.min(dye.h, view.h, maxTexSize) },
  };
}

function replaceCanvasNode(canvas: HTMLCanvasElement): HTMLCanvasElement {
  const next = canvas.cloneNode(false) as HTMLCanvasElement;
  canvas.replaceWith(next);
  return next;
}

// ------------------------------------------------------ pointer math ------
function createFluidPointer(): FluidPointer {
  return {
    initialized: false,
    x: 0,
    y: 0,
    moveCount: 0,
    color: randomFluidColor(),
    queue: [],
  };
}

function resetPointer(pointer: FluidPointer): void {
  pointer.initialized = false;
  pointer.queue.length = 0;
}

function feedPointerMove(pointer: FluidPointer, x: number, y: number): boolean {
  if (!pointer.initialized) {
    pointer.x = x;
    pointer.y = y;
    pointer.initialized = true;
    return false;
  }
  const dx = x - pointer.x;
  const dy = y - pointer.y;
  if (dx * dx + dy * dy < MIN_MOVE_DIST_SQ) return false;
  pointer.moveCount += 1;
  if (pointer.moveCount > COLOR_CYCLE_MOVES) {
    pointer.color = randomFluidColor();
    pointer.moveCount = 0;
  }
  pointer.queue.push({
    x0: pointer.x,
    y0: pointer.y,
    x1: x,
    y1: y,
    color: pointer.color,
  });
  if (pointer.queue.length > MAX_SPLAT_QUEUE) {
    pointer.queue.shift();
  }
  pointer.x = x;
  pointer.y = y;
  return true;
}

function drainPointerSplats(pointer: FluidPointer): SplatSegment[] {
  if (pointer.queue.length === 0) return [];
  const batch = pointer.queue;
  pointer.queue = [];
  return batch;
}

// ---------------------------------------------------- WebGL bootstrap -----
function probeRenderableFormat(
  gl: GLContext,
  internalFormat: number,
  format: number,
  type: number,
): TexFormat | null {
  const tex = gl.createTexture();
  const fbo = gl.createFramebuffer();
  if (!tex || !fbo) {
    if (tex) gl.deleteTexture(tex);
    if (fbo) gl.deleteFramebuffer(fbo);
    return null;
  }
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, 4, 4, 0, format, type, null);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.bindTexture(gl.TEXTURE_2D, null);
  gl.deleteFramebuffer(fbo);
  gl.deleteTexture(tex);
  return ok ? { internalFormat, format } : null;
}

function initWebGL2Formats(gl: WebGL2RenderingContext): FluidGL | null {
  const hasColorFloat =
    Boolean(gl.getExtension('EXT_color_buffer_float')) ||
    Boolean(gl.getExtension('EXT_color_buffer_half_float'));
  if (!hasColorFloat) return null;
  const texType = gl.HALF_FLOAT;
  const formatRGBA = probeRenderableFormat(gl, gl.RGBA16F, gl.RGBA, texType);
  if (!formatRGBA) return null;
  const formatRG = probeRenderableFormat(gl, gl.RG16F, gl.RG, texType) ?? formatRGBA;
  const formatR = probeRenderableFormat(gl, gl.R16F, gl.RED, texType) ?? formatRG;
  const maxTextureSize = Number(gl.getParameter(gl.MAX_TEXTURE_SIZE)) || 4096;
  return {
    gl,
    isWebGL2: true,
    formatRGBA,
    formatRG,
    formatR,
    texType,
    supportLinear: true,
    maxTextureSize,
  };
}

function initWebGL1Formats(gl: WebGLRenderingContext): FluidGL | null {
  const halfFloat = gl.getExtension('OES_texture_half_float');
  if (!halfFloat) return null;
  const cbhf = gl.getExtension('EXT_color_buffer_half_float');
  const supportLinear = Boolean(gl.getExtension('OES_texture_half_float_linear'));
  const texType = halfFloat.HALF_FLOAT_OES;
  const formatRGBA =
    (cbhf ? probeRenderableFormat(gl, cbhf.RGBA16F_EXT, gl.RGBA, texType) : null) ??
    probeRenderableFormat(gl, gl.RGBA, gl.RGBA, texType);
  if (!formatRGBA) return null;
  const maxTextureSize = Number(gl.getParameter(gl.MAX_TEXTURE_SIZE)) || 4096;
  return {
    gl,
    isWebGL2: false,
    formatRGBA,
    formatRG: formatRGBA,
    formatR: formatRGBA,
    texType,
    supportLinear,
    maxTextureSize,
  };
}

function configureGL(gl: GLContext): void {
  gl.clearColor(0, 0, 0, 0);
  gl.disable(gl.BLEND);
  gl.disable(gl.DEPTH_TEST);
}

// -------------------------------------------------- shaders & programs ----
const PROGRAM_KEYS = [
  'clear',
  'display',
  'splat',
  'advection',
  'divergence',
  'curl',
  'vorticity',
  'pressure',
  'gradientSubtract',
] as const;

type ProgramKey = (typeof PROGRAM_KEYS)[number];

interface PendingProgram {
  key: ProgramKey;
  fs: WebGLShader;
  program: WebGLProgram;
}

function startProgramLink(
  gl: GLContext,
  vs: WebGLShader,
  key: ProgramKey,
  source: string,
): PendingProgram | null {
  const fs = gl.createShader(gl.FRAGMENT_SHADER);
  const program = gl.createProgram();
  if (!fs || !program) {
    if (fs) gl.deleteShader(fs);
    if (program) gl.deleteProgram(program);
    return null;
  }
  gl.shaderSource(fs, source);
  gl.compileShader(fs);
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.bindAttribLocation(program, 0, 'aPosition');
  gl.linkProgram(program);
  return { key, fs, program };
}

function finalizeProgram(gl: GLContext, pending: PendingProgram): FluidProgram | null {
  const linked = Boolean(gl.getProgramParameter(pending.program, gl.LINK_STATUS));
  if (!linked) {
    const fsLog = gl.getShaderInfoLog(pending.fs);
    const progLog = gl.getProgramInfoLog(pending.program);
    logError('Smoke', 'program %s failed: %s %s', pending.key, fsLog, progLog);
    gl.deleteShader(pending.fs);
    gl.deleteProgram(pending.program);
    return null;
  }
  gl.deleteShader(pending.fs);
  const locations = new Map<string, WebGLUniformLocation | null>();
  const count = Number(gl.getProgramParameter(pending.program, gl.ACTIVE_UNIFORMS));
  for (let i = 0; i < count; i += 1) {
    const active = gl.getActiveUniform(pending.program, i);
    if (active) {
      locations.set(active.name, gl.getUniformLocation(pending.program, active.name));
    }
  }
  return {
    program: pending.program,
    uniform: (name: string) => locations.get(name) ?? null,
    bind: () => gl.useProgram(pending.program),
  };
}

function deletePrograms(gl: GLContext, list: Array<FluidProgram | null>): void {
  for (const prog of list) {
    if (prog) gl.deleteProgram(prog.program);
  }
}

function buildPrograms(gl: GLContext, supportLinear: boolean): FluidPrograms | null {
  const vs = gl.createShader(gl.VERTEX_SHADER);
  if (!vs) return null;
  gl.shaderSource(vs, BASE_VERT);
  gl.compileShader(vs);

  const sources = {
    clear: CLEAR_FRAG,
    display: supportLinear ? DISPLAY_FRAG : DISPLAY_BILERP_FRAG,
    splat: SPLAT_FRAG,
    advection: supportLinear ? ADVECTION_FRAG : ADVECTION_BILERP_FRAG,
    divergence: DIVERGENCE_FRAG,
    curl: CURL_FRAG,
    vorticity: VORTICITY_FRAG,
    pressure: PRESSURE_FRAG,
    gradientSubtract: GRADIENT_SUBTRACT_FRAG,
  } satisfies Record<ProgramKey, string>;

  const pending: PendingProgram[] = [];
  for (const key of PROGRAM_KEYS) {
    const item = startProgramLink(gl, vs, key, sources[key]);
    if (item) pending.push(item);
  }

  const vsOk = Boolean(gl.getShaderParameter(vs, gl.COMPILE_STATUS));
  if (!vsOk) {
    logError('Smoke', 'vertex shader compile failed: %s', gl.getShaderInfoLog(vs));
  }
  gl.deleteShader(vs);

  const built = new Map<ProgramKey, FluidProgram>();
  for (const item of pending) {
    if (!vsOk) {
      gl.deleteShader(item.fs);
      gl.deleteProgram(item.program);
      continue;
    }
    const prog = finalizeProgram(gl, item);
    if (prog) built.set(item.key, prog);
  }

  if (built.size !== PROGRAM_KEYS.length) {
    deletePrograms(gl, Array.from(built.values()));
    return null;
  }

  return {
    clear: built.get('clear') as FluidProgram,
    display: built.get('display') as FluidProgram,
    splat: built.get('splat') as FluidProgram,
    advection: built.get('advection') as FluidProgram,
    divergence: built.get('divergence') as FluidProgram,
    curl: built.get('curl') as FluidProgram,
    vorticity: built.get('vorticity') as FluidProgram,
    pressure: built.get('pressure') as FluidProgram,
    gradientSubtract: built.get('gradientSubtract') as FluidProgram,
  };
}

function createBlitter(gl: GLContext): FluidBlitter | null {
  const vbo = gl.createBuffer();
  if (!vbo) return null;
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.enableVertexAttribArray(0);
  return {
    blit(target: WebGLFramebuffer | null): void {
      gl.bindFramebuffer(gl.FRAMEBUFFER, target);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },
    dispose(): void {
      gl.deleteBuffer(vbo);
    },
  };
}

// -------------------------------------------------- FBO management --------
function createFBO(gl: GLContext, spec: FBOSpec): FluidFBO | null {
  const texture = gl.createTexture();
  const fbo = gl.createFramebuffer();
  if (!texture || !fbo) {
    if (texture) gl.deleteTexture(texture);
    if (fbo) gl.deleteFramebuffer(fbo);
    return null;
  }
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, spec.filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, spec.filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  if (spec.isWebGL2) {
    (gl as WebGL2RenderingContext).texStorage2D(
      gl.TEXTURE_2D,
      1,
      spec.fmt.internalFormat,
      spec.width,
      spec.height,
    );
  } else {
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      spec.fmt.internalFormat,
      spec.width,
      spec.height,
      0,
      spec.fmt.format,
      spec.texType,
      null,
    );
  }
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.deleteFramebuffer(fbo);
    gl.deleteTexture(texture);
    return null;
  }
  gl.viewport(0, 0, spec.width, spec.height);
  gl.clear(gl.COLOR_BUFFER_BIT);
  return {
    texture,
    fbo,
    width: spec.width,
    height: spec.height,
    attach(unit: number): number {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      return unit;
    },
  };
}

function deleteFBO(gl: GLContext, target: FluidFBO | null): void {
  if (!target) return;
  gl.deleteFramebuffer(target.fbo);
  gl.deleteTexture(target.texture);
}

function createDoubleFBO(gl: GLContext, spec: FBOSpec): FluidDoubleFBO | null {
  const fbo1 = createFBO(gl, spec);
  if (!fbo1) return null;
  const fbo2 = createFBO(gl, spec);
  if (!fbo2) {
    deleteFBO(gl, fbo1);
    return null;
  }
  const pair: FluidDoubleFBO = {
    read: fbo1,
    write: fbo2,
    swap(): void {
      const tmp = pair.read;
      pair.read = pair.write;
      pair.write = tmp;
    },
  };
  return pair;
}

function deleteDoubleFBO(gl: GLContext, pair: FluidDoubleFBO | null): void {
  if (!pair) return;
  deleteFBO(gl, pair.read);
  deleteFBO(gl, pair.write);
}

function deleteAllFBOs(gl: GLContext, fbos: FluidFBOs | null): void {
  if (!fbos) return;
  deleteDoubleFBO(gl, fbos.density);
  deleteDoubleFBO(gl, fbos.velocity);
  deleteFBO(gl, fbos.divergence);
  deleteFBO(gl, fbos.curl);
  deleteDoubleFBO(gl, fbos.pressure);
}

function allocateFBOs(info: FluidGL, sim: Dimensions, dye: Dimensions): FluidFBOs | null {
  const { gl, isWebGL2, formatRGBA, formatRG, formatR, texType, supportLinear } = info;
  const linFilter = supportLinear ? gl.LINEAR : gl.NEAREST;
  const dyeSpec: FBOSpec = {
    width: dye.w,
    height: dye.h,
    fmt: formatRGBA,
    texType,
    filter: linFilter,
    isWebGL2,
  };
  const velSpec: FBOSpec = {
    width: sim.w,
    height: sim.h,
    fmt: formatRG,
    texType,
    filter: linFilter,
    isWebGL2,
  };
  const scalarSpec: FBOSpec = {
    width: sim.w,
    height: sim.h,
    fmt: formatR,
    texType,
    filter: gl.NEAREST,
    isWebGL2,
  };
  const density = createDoubleFBO(gl, dyeSpec);
  const velocity = density ? createDoubleFBO(gl, velSpec) : null;
  const divergence = velocity ? createFBO(gl, scalarSpec) : null;
  const curl = divergence ? createFBO(gl, scalarSpec) : null;
  const pressure = curl ? createDoubleFBO(gl, scalarSpec) : null;
  if (!density || !velocity || !divergence || !curl || !pressure) {
    deleteDoubleFBO(gl, density);
    deleteDoubleFBO(gl, velocity);
    deleteFBO(gl, divergence);
    deleteFBO(gl, curl);
    deleteDoubleFBO(gl, pressure);
    return null;
  }
  return { simW: sim.w, simH: sim.h, dyeW: dye.w, dyeH: dye.h, density, velocity, divergence, curl, pressure };
}

function copyDoubleFBO(
  state: FluidWebGLState,
  prev: FluidDoubleFBO,
  next: FluidDoubleFBO,
): void {
  const { gl } = state.info;
  gl.viewport(0, 0, next.read.width, next.read.height);
  state.programs.clear.bind();
  gl.uniform1i(state.programs.clear.uniform('uTexture'), prev.read.attach(0));
  gl.uniform1f(state.programs.clear.uniform('value'), 1.0);
  state.blitter.blit(next.read.fbo);
}

// ----------------------------------------------- WebGL solver passes ------
function runSplat(state: FluidWebGLState, fbos: FluidFBOs, seg: SplatSegment): void {
  const { gl } = state.info;
  const prog = state.programs.splat;
  const w = Math.max(1, state.viewW);
  const h = Math.max(1, state.viewH);
  const vx = clamp(((seg.x1 - seg.x0) / w) * fbos.simW * VELOCITY_UV_FORCE, -MAX_SPLAT_VELOCITY, MAX_SPLAT_VELOCITY);
  const vy = clamp(-((seg.y1 - seg.y0) / h) * fbos.simH * VELOCITY_UV_FORCE, -MAX_SPLAT_VELOCITY, MAX_SPLAT_VELOCITY);

  prog.bind();
  gl.uniform1f(prog.uniform('aspectRatio'), w / h);
  gl.uniform2f(prog.uniform('pointA'), seg.x0 / w, 1 - seg.y0 / h);
  gl.uniform2f(prog.uniform('pointB'), seg.x1 / w, 1 - seg.y1 / h);
  gl.uniform1f(prog.uniform('radius'), SPLAT_RADIUS);

  gl.viewport(0, 0, fbos.simW, fbos.simH);
  gl.uniform1i(prog.uniform('uTarget'), fbos.velocity.read.attach(0));
  gl.uniform3f(prog.uniform('color'), vx, vy, 0);
  state.blitter.blit(fbos.velocity.write.fbo);
  fbos.velocity.swap();

  gl.viewport(0, 0, fbos.dyeW, fbos.dyeH);
  gl.uniform1i(prog.uniform('uTarget'), fbos.density.read.attach(0));
  gl.uniform3f(
    prog.uniform('color'),
    DYE_SCALE * seg.color[0],
    DYE_SCALE * seg.color[1],
    DYE_SCALE * seg.color[2],
  );
  state.blitter.blit(fbos.density.write.fbo);
  fbos.density.swap();
}

function runVorticity(state: FluidWebGLState, fbos: FluidFBOs, dt: number): void {
  const { gl } = state.info;
  const tx = 1 / fbos.simW;
  const ty = 1 / fbos.simH;
  const { curl, vorticity } = state.programs;

  gl.viewport(0, 0, fbos.simW, fbos.simH);
  curl.bind();
  gl.uniform2f(curl.uniform('texelSize'), tx, ty);
  gl.uniform1i(curl.uniform('uVelocity'), fbos.velocity.read.attach(0));
  state.blitter.blit(fbos.curl.fbo);

  vorticity.bind();
  gl.uniform2f(vorticity.uniform('texelSize'), tx, ty);
  gl.uniform1i(vorticity.uniform('uVelocity'), fbos.velocity.read.attach(0));
  gl.uniform1i(vorticity.uniform('uCurl'), fbos.curl.attach(1));
  gl.uniform1f(vorticity.uniform('curl'), CURL_STRENGTH);
  gl.uniform1f(vorticity.uniform('dt'), dt);
  state.blitter.blit(fbos.velocity.write.fbo);
  fbos.velocity.swap();
}

function runPressureProjection(state: FluidWebGLState, fbos: FluidFBOs): void {
  const { gl } = state.info;
  const tx = 1 / fbos.simW;
  const ty = 1 / fbos.simH;
  const { divergence, clear, pressure, gradientSubtract } = state.programs;

  gl.viewport(0, 0, fbos.simW, fbos.simH);
  divergence.bind();
  gl.uniform2f(divergence.uniform('texelSize'), tx, ty);
  gl.uniform1i(divergence.uniform('uVelocity'), fbos.velocity.read.attach(0));
  state.blitter.blit(fbos.divergence.fbo);

  clear.bind();
  gl.uniform1i(clear.uniform('uTexture'), fbos.pressure.read.attach(0));
  gl.uniform1f(clear.uniform('value'), PRESSURE_DISSIPATION);
  state.blitter.blit(fbos.pressure.write.fbo);
  fbos.pressure.swap();

  pressure.bind();
  gl.uniform2f(pressure.uniform('texelSize'), tx, ty);
  gl.uniform1i(pressure.uniform('uDivergence'), fbos.divergence.attach(0));
  for (let i = 0; i < PRESSURE_ITERATIONS; i += 1) {
    gl.uniform1i(pressure.uniform('uPressure'), fbos.pressure.read.attach(1));
    state.blitter.blit(fbos.pressure.write.fbo);
    fbos.pressure.swap();
  }

  gradientSubtract.bind();
  gl.uniform2f(gradientSubtract.uniform('texelSize'), tx, ty);
  gl.uniform1i(gradientSubtract.uniform('uPressure'), fbos.pressure.read.attach(0));
  gl.uniform1i(gradientSubtract.uniform('uVelocity'), fbos.velocity.read.attach(1));
  state.blitter.blit(fbos.velocity.write.fbo);
  fbos.velocity.swap();
}

function runAdvection(state: FluidWebGLState, fbos: FluidFBOs, dt: number): void {
  const { gl, supportLinear } = state.info;
  const prog = state.programs.advection;
  const frameScale = dt * 60;
  const velDiss = Math.pow(VELOCITY_DISSIPATION, frameScale);
  const dyeDiss = Math.pow(DENSITY_DISSIPATION, frameScale);
  const simTx = 1 / fbos.simW;
  const simTy = 1 / fbos.simH;

  prog.bind();
  gl.uniform2f(prog.uniform('texelSize'), simTx, simTy);
  if (!supportLinear) {
    gl.uniform2f(prog.uniform('dyeTexelSize'), simTx, simTy);
  }
  gl.uniform1f(prog.uniform('dt'), dt);

  gl.viewport(0, 0, fbos.simW, fbos.simH);
  const velUnit = fbos.velocity.read.attach(0);
  gl.uniform1i(prog.uniform('uVelocity'), velUnit);
  gl.uniform1i(prog.uniform('uSource'), velUnit);
  gl.uniform1f(prog.uniform('dissipation'), velDiss);
  state.blitter.blit(fbos.velocity.write.fbo);
  fbos.velocity.swap();

  gl.viewport(0, 0, fbos.dyeW, fbos.dyeH);
  if (!supportLinear) {
    gl.uniform2f(prog.uniform('dyeTexelSize'), 1 / fbos.dyeW, 1 / fbos.dyeH);
  }
  gl.uniform1i(prog.uniform('uVelocity'), fbos.velocity.read.attach(0));
  gl.uniform1i(prog.uniform('uSource'), fbos.density.read.attach(1));
  gl.uniform1f(prog.uniform('dissipation'), dyeDiss);
  state.blitter.blit(fbos.density.write.fbo);
  fbos.density.swap();
}

function runDisplay(state: FluidWebGLState, fbos: FluidFBOs): void {
  const { gl, supportLinear } = state.info;
  const prog = state.programs.display;
  gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
  prog.bind();
  if (!supportLinear) {
    gl.uniform2f(prog.uniform('texelSize'), 1 / fbos.dyeW, 1 / fbos.dyeH);
  }
  gl.uniform1i(prog.uniform('uTexture'), fbos.density.read.attach(0));
  state.blitter.blit(null);
}

function clearTarget(gl: GLContext, fbo: FluidFBO): void {
  gl.viewport(0, 0, fbo.width, fbo.height);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.fbo);
  gl.clear(gl.COLOR_BUFFER_BIT);
}

function clearAllTargets(gl: GLContext, fbos: FluidFBOs): void {
  clearTarget(gl, fbos.density.read);
  clearTarget(gl, fbos.density.write);
  clearTarget(gl, fbos.velocity.read);
  clearTarget(gl, fbos.velocity.write);
  clearTarget(gl, fbos.divergence);
  clearTarget(gl, fbos.curl);
  clearTarget(gl, fbos.pressure.read);
  clearTarget(gl, fbos.pressure.write);
  gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.clear(gl.COLOR_BUFFER_BIT);
}

function resizeWebGLState(state: FluidWebGLState): void {
  const { gl, maxTextureSize } = state.info;
  if (gl.isContextLost()) return;
  const view = measureCanvas(state.canvas);
  if (view.w <= 0 || view.h <= 0) return;
  const targetW = Math.min(maxTextureSize, view.w);
  const targetH = Math.min(maxTextureSize, view.h);
  state.viewW = view.w;
  state.viewH = view.h;
  const { sim, dye } = computeGridSizes(view, maxTextureSize);
  const sameGrid =
    state.fbos !== null &&
    state.fbos.simW === sim.w &&
    state.fbos.simH === sim.h &&
    state.fbos.dyeW === dye.w &&
    state.fbos.dyeH === dye.h;
  if (sameGrid) {
    if (state.canvas.width !== targetW) state.canvas.width = targetW;
    if (state.canvas.height !== targetH) state.canvas.height = targetH;
    return;
  }
  const nextFbos = allocateFBOs(state.info, sim, dye);
  if (!nextFbos) return;
  state.canvas.width = targetW;
  state.canvas.height = targetH;
  if (state.fbos) {
    copyDoubleFBO(state, state.fbos.density, nextFbos.density);
    copyDoubleFBO(state, state.fbos.velocity, nextFbos.velocity);
    deleteAllFBOs(gl, state.fbos);
  }
  state.fbos = nextFbos;
}

function stepWebGLState(state: FluidWebGLState, dt: number, pointer: FluidPointer): boolean {
  const { gl } = state.info;
  const fbos = state.fbos;
  if (gl.isContextLost() || !fbos) return false;
  const splats = drainPointerSplats(pointer);
  state.idleSeconds = splats.length > 0 ? 0 : state.idleSeconds + dt;
  if (state.idleSeconds >= IDLE_TIMEOUT_SEC) {
    clearAllTargets(gl, fbos);
    return false;
  }
  for (const seg of splats) {
    runSplat(state, fbos, seg);
  }
  runVorticity(state, fbos, dt);
  runPressureProjection(state, fbos);
  runAdvection(state, fbos, dt);
  runDisplay(state, fbos);
  return true;
}

function disposeWebGLState(state: FluidWebGLState, loseContext: boolean): void {
  const { gl } = state.info;
  if (!gl.isContextLost()) {
    deleteAllFBOs(gl, state.fbos);
    state.blitter.dispose();
    deletePrograms(gl, Object.values(state.programs));
    if (loseContext) gl.getExtension('WEBGL_lose_context')?.loseContext();
  }
  state.fbos = null;
}

function buildWebGLBackend(canvas: HTMLCanvasElement, info: FluidGL): FluidBackend | null {
  const { gl, supportLinear, maxTextureSize } = info;
  const view = measureCanvas(canvas);
  if (view.w <= 0 || view.h <= 0) return null;
  canvas.width = Math.min(maxTextureSize, view.w);
  canvas.height = Math.min(maxTextureSize, view.h);
  configureGL(gl);

  const programs = buildPrograms(gl, supportLinear);
  if (!programs) return null;
  const blitter = createBlitter(gl);
  if (!blitter) {
    deletePrograms(gl, Object.values(programs));
    return null;
  }
  const { sim, dye } = computeGridSizes(view, maxTextureSize);
  const fbos = allocateFBOs(info, sim, dye);
  if (!fbos) {
    blitter.dispose();
    deletePrograms(gl, Object.values(programs));
    return null;
  }
  const state: FluidWebGLState = {
    canvas,
    info,
    programs,
    blitter,
    fbos,
    viewW: view.w,
    viewH: view.h,
    idleSeconds: IDLE_TIMEOUT_SEC,
  };
  log(
    'Smoke',
    'WebGL%d fluid active (%dx%d sim, %dx%d dye, linear=%s)',
    info.isWebGL2 ? 2 : 1,
    sim.w,
    sim.h,
    dye.w,
    dye.h,
    supportLinear,
  );

  return {
    resize: () => resizeWebGLState(state),
    step: (dt, pointer) => stepWebGLState(state, dt, pointer),
    clear(): void {
      if (gl.isContextLost() || !state.fbos) return;
      state.idleSeconds = IDLE_TIMEOUT_SEC;
      clearAllTargets(gl, state.fbos);
    },
    dispose: (loseContext) => disposeWebGLState(state, loseContext),
  };
}

function tryWebGLAttempt(
  canvas: HTMLCanvasElement,
  kind: 'webgl2' | 'webgl',
): { canvas: HTMLCanvasElement; backend: FluidBackend | null } {
  const attrs: WebGLContextAttributes = {
    alpha: true,
    depth: false,
    stencil: false,
    antialias: false,
    powerPreference: 'low-power',
  };
  const gl =
    kind === 'webgl2'
      ? canvas.getContext('webgl2', attrs)
      : canvas.getContext('webgl', attrs) ??
        (canvas.getContext('experimental-webgl', attrs) as WebGLRenderingContext | null);
  if (!gl) return { canvas, backend: null };
  const info =
    kind === 'webgl2'
      ? initWebGL2Formats(gl as WebGL2RenderingContext)
      : initWebGL1Formats(gl);
  if (info) {
    const backend = buildWebGLBackend(canvas, info);
    if (backend) return { canvas, backend };
  }
  if (!gl.isContextLost()) {
    gl.getExtension('WEBGL_lose_context')?.loseContext();
  }
  return { canvas: replaceCanvasNode(canvas), backend: null };
}

// ------------------------------------------- Canvas2D smoke fallback ------
interface SmokePuff {
  x: number;
  y: number;
  vx: number;
  vy: number;
  r: number;
  alpha: number;
  sprite: HTMLCanvasElement;
}

function rgbKey(color: RGB): string {
  const r = Math.min(255, Math.round(color[0] * 212));
  const g = Math.min(255, Math.round(color[1] * 212));
  const b = Math.min(255, Math.round(color[2] * 212));
  return `${r},${g},${b}`;
}

function createPuffSprite(rgb: string): HTMLCanvasElement {
  const off = document.createElement('canvas');
  off.width = FALLBACK_SPRITE_SIZE;
  off.height = FALLBACK_SPRITE_SIZE;
  const octx = off.getContext('2d');
  if (octx) {
    const half = FALLBACK_SPRITE_SIZE / 2;
    const grad = octx.createRadialGradient(half, half, 0, half, half, half);
    grad.addColorStop(0, `rgba(${rgb},1)`);
    grad.addColorStop(0.45, `rgba(${rgb},0.42)`);
    grad.addColorStop(1, `rgba(${rgb},0)`);
    octx.fillStyle = grad;
    octx.fillRect(0, 0, FALLBACK_SPRITE_SIZE, FALLBACK_SPRITE_SIZE);
  }
  return off;
}

function drawCanvas2DPuffs(
  ctx: CanvasRenderingContext2D,
  puffs: SmokePuff[],
  dt: number,
): boolean {
  if (puffs.length === 0) return false;
  const frameScale = dt * 60;
  const drag = Math.pow(0.94, frameScale);
  const fade = Math.pow(0.955, frameScale);
  ctx.globalCompositeOperation = 'lighter';
  for (let i = puffs.length - 1; i >= 0; i -= 1) {
    const puff = puffs[i];
    puff.x += puff.vx * dt;
    puff.y += puff.vy * dt;
    puff.vx *= drag;
    puff.vy *= drag;
    puff.r += 54 * dt;
    puff.alpha *= fade;
    if (puff.alpha < 0.008) {
      puffs.splice(i, 1);
      continue;
    }
    ctx.globalAlpha = puff.alpha;
    ctx.drawImage(puff.sprite, puff.x - puff.r, puff.y - puff.r, puff.r * 2, puff.r * 2);
  }
  ctx.globalAlpha = 1;
  ctx.globalCompositeOperation = 'source-over';
  return puffs.length > 0;
}

function createCanvas2DBackend(canvas: HTMLCanvasElement): FluidBackend | null {
  const view = measureCanvas(canvas);
  if (view.w <= 0 || view.h <= 0) return null;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  const puffs: SmokePuff[] = [];
  let cachedKey = '';
  let cachedSprite = createPuffSprite('180,220,255');
  let viewW = view.w;
  let viewH = view.h;
  canvas.width = Math.min(4096, viewW);
  canvas.height = Math.min(4096, viewH);
  log('Smoke', 'Canvas2D fluid fallback active');

  const spriteFor = (color: RGB): HTMLCanvasElement => {
    const key = rgbKey(color);
    if (key !== cachedKey) {
      cachedKey = key;
      cachedSprite = createPuffSprite(key);
    }
    return cachedSprite;
  };

  return {
    resize(): void {
      const next = measureCanvas(canvas);
      if (next.w <= 0 || next.h <= 0) return;
      viewW = next.w;
      viewH = next.h;
      const targetW = Math.min(4096, viewW);
      const targetH = Math.min(4096, viewH);
      if (canvas.width !== targetW) canvas.width = targetW;
      if (canvas.height !== targetH) canvas.height = targetH;
    },
    step(dt: number, pointer: FluidPointer): boolean {
      const splats = drainPointerSplats(pointer);
      const scaleX = canvas.width / Math.max(1, viewW);
      const scaleY = canvas.height / Math.max(1, viewH);
      for (const seg of splats) {
        if (puffs.length >= FALLBACK_MAX_PUFFS) puffs.shift();
        puffs.push({
          x: seg.x1 * scaleX,
          y: seg.y1 * scaleY,
          vx: clamp((seg.x1 - seg.x0) * 18 * scaleX, -900, 900),
          vy: clamp((seg.y1 - seg.y0) * 18 * scaleY, -900, 900),
          r: 44,
          alpha: 0.34,
          sprite: spriteFor(seg.color),
        });
      }
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      return drawCanvas2DPuffs(ctx, puffs, dt);
    },
    clear(): void {
      puffs.length = 0;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    },
    dispose(): void {
      puffs.length = 0;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    },
  };
}

// -------------------------------------------------------- public driver ---
function mountBackend(canvas: HTMLCanvasElement): MountedBackend | null {
  const gl2 = tryWebGLAttempt(canvas, 'webgl2');
  if (gl2.backend) return { canvas: gl2.canvas, backend: gl2.backend };
  const gl1 = tryWebGLAttempt(gl2.canvas, 'webgl');
  if (gl1.backend) return { canvas: gl1.canvas, backend: gl1.backend };
  const c2d = createCanvas2DBackend(gl1.canvas);
  if (c2d) return { canvas: gl1.canvas, backend: c2d };
  return null;
}

function replaySamples(pointer: FluidPointer, samples?: readonly PointerSample[]): void {
  if (!samples || samples.length === 0) return;
  for (const pt of samples) {
    feedPointerMove(pointer, pt.x, pt.y);
  }
}

class SmokeEngineDriver {
  private canvas: HTMLCanvasElement;
  private readonly mqls: MediaGuards;
  private readonly pointer: FluidPointer;
  private readonly overlayObserver: MutationObserver;
  private overlayOpen: boolean;
  private disposed = false;
  private contextLost = false;
  private running = false;
  private raf = 0;
  private lastTime = 0;
  private resizeTimer = 0;
  private backend: FluidBackend | null = null;

  constructor(canvas: HTMLCanvasElement, initialSamples?: readonly PointerSample[]) {
    this.canvas = canvas;
    this.mqls = {
      fine: window.matchMedia('(hover: hover) and (pointer: fine)'),
      reduced: window.matchMedia('(prefers-reduced-motion: reduce)'),
      forced: window.matchMedia('(forced-colors: active)'),
      contrast: window.matchMedia('(prefers-contrast: more)'),
    };
    this.pointer = createFluidPointer();
    this.overlayOpen = document.body.classList.contains('overlay-open');
    this.overlayObserver = new MutationObserver(this.onOverlayMutation);
    this.overlayObserver.observe(document.body, { attributes: true, attributeFilter: ['class'] });
    this.initBackend(initialSamples);
    this.bindEvents();
  }

  private isEnabled(): boolean {
    return (
      !this.disposed &&
      this.mqls.fine.matches &&
      !this.mqls.reduced.matches &&
      !this.mqls.forced.matches &&
      !this.mqls.contrast.matches
    );
  }

  private canRun(): boolean {
    return (
      this.isEnabled() &&
      !this.overlayOpen &&
      !this.contextLost &&
      !document.hidden &&
      this.backend !== null
    );
  }

  private setCanvasVisible(visible: boolean): void {
    this.canvas.style.visibility = visible ? 'visible' : 'hidden';
  }

  private bindCanvasContextListeners(): void {
    this.canvas.addEventListener('webglcontextlost', this.onContextLost);
    this.canvas.addEventListener('webglcontextrestored', this.onContextRestored);
    this.canvas.addEventListener('contextlost', this.onContextLost);
    this.canvas.addEventListener('contextrestored', this.onContextRestored);
  }

  private unbindCanvasContextListeners(): void {
    this.canvas.removeEventListener('webglcontextlost', this.onContextLost);
    this.canvas.removeEventListener('webglcontextrestored', this.onContextRestored);
    this.canvas.removeEventListener('contextlost', this.onContextLost);
    this.canvas.removeEventListener('contextrestored', this.onContextRestored);
  }

  private mountFreshBackend(): boolean {
    this.canvas.hidden = false;
    this.setCanvasVisible(false);
    const prevCanvas = this.canvas;
    const mounted = mountBackend(prevCanvas);
    if (!mounted) {
      this.backend = null;
      this.canvas.hidden = true;
      return false;
    }
    if (mounted.canvas !== prevCanvas) {
      this.unbindCanvasContextListeners();
      this.canvas = mounted.canvas;
      this.canvas.hidden = false;
      this.setCanvasVisible(false);
      this.bindCanvasContextListeners();
    }
    this.backend = mounted.backend;
    return true;
  }

  private initBackend(initialSamples?: readonly PointerSample[]): void {
    if (!this.isEnabled()) {
      this.canvas.hidden = true;
      this.setCanvasVisible(false);
      return;
    }
    if (!this.mountFreshBackend()) return;
    if (this.canRun()) {
      replaySamples(this.pointer, initialSamples);
      if (this.pointer.queue.length > 0) this.wakeLoop();
    }
  }

  private stopLoop(): void {
    this.running = false;
    this.lastTime = 0;
    cancelAnimationFrame(this.raf);
  }

  private suspendAndClear(resetInput: boolean): void {
    this.stopLoop();
    if (resetInput) resetPointer(this.pointer);
    this.backend?.clear();
    this.setCanvasVisible(false);
  }

  private wakeLoop(): void {
    if (this.running || !this.canRun()) return;
    this.running = true;
    this.lastTime = 0;
    this.setCanvasVisible(true);
    this.raf = requestAnimationFrame(this.tick);
  }

  private readonly tick = (now: number): void => {
    if (!this.running || !this.canRun() || !this.backend) {
      this.stopLoop();
      return;
    }
    const dt =
      this.lastTime > 0 ? clamp((now - this.lastTime) / 1000, 0.001, MAX_DT) : MAX_DT;
    this.lastTime = now;
    if (!this.backend.step(dt, this.pointer)) {
      this.stopLoop();
      this.setCanvasVisible(false);
      return;
    }
    this.raf = requestAnimationFrame(this.tick);
  };

  private readonly onPointerMove = (e: PointerEvent): void => {
    if (e.pointerType === 'touch' || !this.canRun()) return;
    const coalesced = e.getCoalescedEvents?.() ?? null;
    const events = coalesced && coalesced.length > 0 ? coalesced : [e];
    let queued = false;
    for (const pt of events) {
      if (feedPointerMove(this.pointer, pt.clientX, pt.clientY)) queued = true;
    }
    if (queued) this.wakeLoop();
  };

  private readonly onPointerReset = (): void => {
    resetPointer(this.pointer);
  };

  private readonly onResize = (): void => {
    window.clearTimeout(this.resizeTimer);
    this.resizeTimer = window.setTimeout(() => {
      this.resizeTimer = 0;
      if (this.isEnabled() && !this.contextLost) this.backend?.resize();
    }, RESIZE_DEBOUNCE_MS);
  };

  private readonly onVisibilityChange = (): void => {
    if (document.hidden) {
      this.suspendAndClear(true);
    }
  };

  private readonly onPageHide = (): void => {
    this.suspendAndClear(true);
  };

  private readonly onContextLost = (e: Event): void => {
    e.preventDefault();
    this.contextLost = true;
    this.stopLoop();
    resetPointer(this.pointer);
    this.setCanvasVisible(false);
    log('Smoke', 'Canvas context lost');
  };

  private readonly onContextRestored = (): void => {
    this.contextLost = false;
    if (!this.isEnabled()) return;
    this.backend?.dispose(false);
    this.backend = null;
    if (!this.mountFreshBackend()) return;
    if (this.canRun() && this.pointer.queue.length > 0) this.wakeLoop();
  };

  private readonly onMediaChange = (): void => {
    if (this.disposed) return;
    if (!this.isEnabled()) {
      this.suspendAndClear(true);
      this.canvas.hidden = true;
      return;
    }
    this.canvas.hidden = false;
    if (!this.backend) {
      this.mountFreshBackend();
    } else if (!this.contextLost) {
      this.backend.resize();
    }
  };

  private readonly onOverlayMutation = (): void => {
    const next = document.body.classList.contains('overlay-open');
    if (next === this.overlayOpen) return;
    this.overlayOpen = next;
    if (this.overlayOpen) {
      this.suspendAndClear(true);
    } else {
      resetPointer(this.pointer);
    }
  };

  private bindEvents(): void {
    this.bindCanvasContextListeners();
    this.mqls.fine.addEventListener('change', this.onMediaChange);
    this.mqls.reduced.addEventListener('change', this.onMediaChange);
    this.mqls.forced.addEventListener('change', this.onMediaChange);
    this.mqls.contrast.addEventListener('change', this.onMediaChange);
    window.addEventListener('resize', this.onResize, { passive: true });
    window.addEventListener('blur', this.onPointerReset);
    window.addEventListener('pagehide', this.onPageHide);
    document.documentElement.addEventListener('pointerleave', this.onPointerReset);
    document.addEventListener('pointermove', this.onPointerMove, { passive: true });
    document.addEventListener('visibilitychange', this.onVisibilityChange);
  }

  dispose(): void {
    this.disposed = true;
    this.stopLoop();
    resetPointer(this.pointer);
    if (this.resizeTimer) {
      window.clearTimeout(this.resizeTimer);
      this.resizeTimer = 0;
    }
    this.overlayObserver.disconnect();
    this.unbindCanvasContextListeners();
    this.mqls.fine.removeEventListener('change', this.onMediaChange);
    this.mqls.reduced.removeEventListener('change', this.onMediaChange);
    this.mqls.forced.removeEventListener('change', this.onMediaChange);
    this.mqls.contrast.removeEventListener('change', this.onMediaChange);
    window.removeEventListener('resize', this.onResize);
    window.removeEventListener('blur', this.onPointerReset);
    window.removeEventListener('pagehide', this.onPageHide);
    document.documentElement.removeEventListener('pointerleave', this.onPointerReset);
    document.removeEventListener('pointermove', this.onPointerMove);
    document.removeEventListener('visibilitychange', this.onVisibilityChange);
    this.backend?.dispose(true);
    this.backend = null;
  }
}

export function startSmokeEngine(
  canvas: HTMLCanvasElement,
  initialSamples?: readonly PointerSample[],
): () => void {
  const driver = new SmokeEngineDriver(canvas, initialSamples);
  return () => driver.dispose();
}
