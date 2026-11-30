/** WebGL aurora background from the Oculus aurora artifact. */
(function () {
  const canvas = document.getElementById("aurora");
  if (!canvas) return;

  const gl = canvas.getContext("webgl", { alpha: false, antialias: false });
  if (!gl) {
    canvas.style.background = "#04050b";
    return;
  }

  const vs = "attribute vec2 p;void main(){gl_Position=vec4(p,0.,1.);}";
  const fs = `precision highp float;
uniform vec2 r;uniform float t;uniform float I;uniform float S;uniform vec3 cA;uniform vec3 cB;uniform vec3 cC;
float h(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
float n(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+vec2(1,1)),f.x),f.y);}
float fbm(vec2 p){float v=0.,a=.5;mat2 m=mat2(1.6,1.2,-1.2,1.6);for(int i=0;i<5;i++){v+=a*n(p);p=m*p;a*=.5;}return v;}
void main(){
 vec2 uv=gl_FragCoord.xy/r.y; float asp=r.x/r.y; vec2 q=gl_FragCoord.xy/r;
 vec3 col=mix(vec3(.012,.014,.035),vec3(.03,.02,.07),q.y);
 vec2 sp=gl_FragCoord.xy/2.; float st=h(floor(sp)); col+=vec3(.9,.9,1.)*step(.9975,st)*(.5+.5*sin(t*2.+st*90.))*smoothstep(.3,.9,q.y)*S;
 vec2 c=vec2(asp*.5,.62); vec2 d=uv-c;
 vec2 w=vec2(fbm(uv*1.4+vec2(t*.04,0.)),fbm(uv*1.4+vec2(5.2,t*.05)));
 float cloud=fbm(uv*1.8+w*2.2+vec2(0.,-t*.03));
 float mask=exp(-dot(d*vec2(.9,1.3),d*vec2(.9,1.3))*3.2);
 float blob=smoothstep(.35,.85,cloud)*mask;
 float hue=fbm(uv*.9+w+t*.02);
 vec3 bc=mix(cA,cB,smoothstep(.3,.55,hue)); bc=mix(bc,cC,smoothstep(.55,.75,hue));
 col+=bc*blob*1.1;
 for(int i=0;i<3;i++){
  float fi=float(i);
  float wx=uv.x+.35*fbm(vec2(uv.x*.6+fi*3.,t*.03+fi*7.));
  float base=.52+fi*.11+.16*(fbm(vec2(wx*.9+fi*4.1,t*.06+fi))-.5);
  float dy=uv.y-base;
  float cur=smoothstep(-.015,.01,dy)*exp(-max(dy,0.)*(3.+fi*1.5));
  float rays=pow(fbm(vec2(wx*14.+fi*11.,t*.35+dy*.6)),2.2)*2.2;
  float pulse=.5+.8*fbm(vec2(wx*1.6-t*.07,fi*2.));
  vec3 ac=mix(cC,cB,smoothstep(0.,.08,dy)); ac=mix(ac,cA,smoothstep(.06,.32,dy));
  col+=ac*cur*rays*pulse*(.55-fi*.12);
 }
 col*=I; col=1.-exp(-col*1.35);
 col*=1.-.55*pow(length(q-.5)*1.2,2.);
 gl_FragColor=vec4(col,1.);
}`;

  function mk(type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    return s;
  }

  const pr = gl.createProgram();
  gl.attachShader(pr, mk(gl.VERTEX_SHADER, vs));
  gl.attachShader(pr, mk(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(pr);
  gl.useProgram(pr);

  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(pr, "p");
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

  const U = (k) => gl.getUniformLocation(pr, k);
  const u = { r: U("r"), t: U("t"), I: U("I"), S: U("S"), a: U("cA"), b: U("cB"), c: U("cC") };
  const hex = (x) => [1, 3, 5].map((i) => parseInt(x.slice(i, i + 2), 16) / 255);

  const cfg = {
    speed: 1,
    intensity: 1,
    stars: true,
    top: "#8a4dff",
    mid: "#3d7bff",
    edge: "#f3d26a",
  };

  function resize() {
    const s = 0.6 * Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, canvas.clientWidth * s);
    canvas.height = Math.max(1, canvas.clientHeight * s);
    gl.viewport(0, 0, canvas.width, canvas.height);
  }

  resize();
  window.addEventListener("resize", resize);

  let last = performance.now();
  let time = 0;
  function loop(now) {
    time += ((now - last) / 1000) * cfg.speed;
    last = now;
    gl.uniform2f(u.r, canvas.width, canvas.height);
    gl.uniform1f(u.t, time + 20);
    gl.uniform1f(u.I, cfg.intensity);
    gl.uniform1f(u.S, cfg.stars ? 1 : 0);
    gl.uniform3fv(u.a, hex(cfg.top));
    gl.uniform3fv(u.b, hex(cfg.mid));
    gl.uniform3fv(u.c, hex(cfg.edge));
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    requestAnimationFrame(loop);
  }
  requestAnimationFrame(loop);
})();
