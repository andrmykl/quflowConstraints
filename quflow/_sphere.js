// The notebook and standalone page share the same renderer and controls.
const template = `
<style>
  .qf {
    box-sizing:border-box; width:100%; max-width:800px; margin:auto;
    background:#f8fafc; color:#192b41; border:1px solid #dae2eb; border-radius:14px;
    padding:14px clamp(12px, 3%, 26px) 16px;
    font:14px/1.4 system-ui,sans-serif; font-variant-numeric:tabular-nums;
  }
  .qf * {box-sizing:border-box}
  .qf .row {display:flex; align-items:center; gap:12px}
  .qf .top {justify-content:space-between; flex-wrap:wrap}
  .qf .top strong {font:600 15px ui-monospace,monospace}
  .qf button {
    cursor:pointer; border:1px solid #cad6e3; color:inherit; background:white;
    border-radius:7px; font:500 13px system-ui,sans-serif; padding:7px 12px;
  }
  .qf button:hover {background:#edf2f7}
  .qf button:disabled {opacity:.55; cursor:default}
  .qf .play {min-width:80px; border-color:#153e63; background:#153e63; color:white}
  .qf .play:hover {background:#215782}
  .qf input {width:100%; min-width:40px; margin:0; cursor:pointer; accent-color:#215782}
  .qf .stage {
    position:relative; width:min(100%, 490px); aspect-ratio:1; margin:0 auto;
    cursor:grab; touch-action:none; user-select:none;
  }
  .qf .stage:active {cursor:grabbing}
  .qf .stage canvas {position:absolute; inset:0; width:100%; height:100%}
  .qf .legend {max-width:285px; margin:4px auto 0}
  .qf .legend canvas {width:100%; display:block; height:9px; border-radius:2px}
  .qf .values {justify-content:space-between; font-size:12px}
  .qf .values span {flex:1}
  .qf .values span:last-child {text-align:right}
  .qf .values span:nth-child(2) {text-align:center}
  .qf .hint {color:#52657a; text-align:center; font-size:12px; margin:10px 0 14px}
  .qf .counter {white-space:nowrap; font-size:13px}
</style>
<div class="qf">
  <div class="row top">
    <strong></strong>
    <button type="button" class="reset">Reset view</button>
  </div>
  <div class="stage">
    <canvas aria-label="Draggable simulation sphere"></canvas>
    <canvas aria-hidden="true"></canvas>
  </div>
  <div class="legend">
    <canvas width="256" height="1" aria-label="Field color scale"></canvas>
    <div class="values row"><span></span><span>0</span><span></span></div>
  </div>
  <div class="hint">Drag to rotate · Scroll to zoom</div>
  <div class="row">
    <button type="button" class="play">Play</button>
    <input type="range" min="0" value="0" step="1" aria-label="Simulation frame">
    <span class="counter"></span>
  </div>
</div>`;

// Orthographic projection. One triangle covers the canvas. Reconstruct the
// visible hemisphere per pixel so even a zoomed-in silhouette stays smooth.
const vertex = `#version 300 es
out vec2 position;
void main() {
    position = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
    gl_Position = vec4(position, 0.0, 1.0);
}`;

const fragment = `#version 300 es
precision highp float;
in vec2 position;
out vec4 color;
uniform sampler2D field;
uniform sampler2D palette;
uniform mat4 view;
uniform float zoom;
uniform float pole;
const float PI = 3.141592653589793;
void main() {
    vec2 xy = position / zoom;
    float radius = length(xy);
    float pixel = fwidth(radius);
    vec3 normal = vec3(xy, sqrt(max(0.0, 1.0 - dot(xy, xy))));
    // The transpose of the rotation maps screen coordinates back to the field.
    vec3 p = normal * mat3(view);
    float longitude = atan(p.x, p.z);
    float theta = acos(clamp(-p.y, -1.0, 1.0));

    // MW samples: phi_k = 2*pi*k / width, theta_j = (2*j+1)*pi / width.
    // Include the half-texel offset and wrap only in longitude.
    vec2 size = vec2(textureSize(field, 0));
    float u = 0.5 + longitude / (2.0*PI) + 0.5 / size.x;
    float row = theta * size.x / (2.0*PI);
    float value = texture(field, vec2(u, row / size.y)).r;
    // The first latitude ring does not include the pole.
    value = mix(pole, value, min(1.0, 2.0*row));
    vec3 rgb = texture(palette, vec2((255.0*value + 0.5)/256.0, 0.5)).rgb;
    float alpha = 1.0 - smoothstep(1.0 - pixel, 1.0, radius);
    color = vec4(rgb * (1.0 - 0.16 * pow(1.0 - normal.z, 2.0)), alpha);
}`;

function renderer(canvas, n, colors) {
    const gl = canvas.getContext("webgl2", {premultipliedAlpha:false});
    if (!gl) throw new Error("WebGL 2 is unavailable. Enable hardware acceleration or open the exported HTML in a WebGL 2 browser.");
    const width = 2 * n - 1;
    if (width > gl.getParameter(gl.MAX_TEXTURE_SIZE)) throw new Error("Grid exceeds the WebGL texture size limit.");

    const program = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
        const shader = gl.createShader(type);
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
        gl.attachShader(program, shader);
        gl.deleteShader(shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    const uniform = name => gl.getUniformLocation(program, name);
    const view = uniform("view"), zoom = uniform("zoom"), pole = uniform("pole");
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); // QuFlow longitude counts are odd.
    function texture(name, unit, wrap) {
        const tex = gl.createTexture();
        gl.activeTexture(gl.TEXTURE0 + unit);
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrap);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.uniform1i(uniform(name), unit);
        return tex;
    }
    const palette = texture("palette", 1, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, colors);
    const field = texture("field", 0, gl.REPEAT);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.R8, width, n);
    return {
        upload(data) {
            gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, n, gl.RED, gl.UNSIGNED_BYTE, data);
            gl.uniform1f(pole, data.subarray(0, width).reduce((a, b) => a + b, 0) / (255 * width));
        },
        draw(rotation, scale) {
            gl.viewport(0, 0, canvas.width, canvas.height);
            gl.uniformMatrix4fv(view, false, rotation.toFloat32Array());
            gl.uniform1f(zoom, scale);
            gl.drawArrays(gl.TRIANGLES, 0, 3);
        },
        dispose() {
            gl.deleteTexture(field);
            gl.deleteTexture(palette);
            gl.deleteProgram(program);
        },
    };
}

// Fixed level sets only need redrawing when the view changes. Clip at z=0
// so a contour turning behind the globe never runs across its front.
function drawOutlines(canvas, lines, view, zoom) {
    const ctx = canvas.getContext("2d");
    const center = canvas.width / 2, radius = center * zoom;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.lineWidth = 1.5 * canvas.width / canvas.clientWidth;
    ctx.strokeStyle = "#101c2b";
    ctx.lineJoin = "round";
    ctx.beginPath();
    for (const line of lines) {
        let last;
        for (const [x, y, z] of line) {
            const point = view.transformPoint({x, y, z});
            if (last && (last.z < 0) !== (point.z < 0)) {
                const t = last.z / (last.z - point.z);
                const u = center + radius * (last.x + t * (point.x - last.x));
                const v = center - radius * (last.y + t * (point.y - last.y));
                if (last.z < 0) ctx.moveTo(u, v);
                else ctx.lineTo(u, v);
            }
            if (point.z >= 0) {
                const u = center + radius * point.x, v = center - radius * point.y;
                if (last) ctx.lineTo(u, v);
                else ctx.moveTo(u, v);
            }
            last = point;
        }
    }
    ctx.stroke();
}

function mount(el, config, frames) {
    el.innerHTML = template;
    const find = selector => el.querySelector(selector);
    const stage = find(".stage"), [canvas, overlay] = stage.querySelectorAll("canvas");
    const play = find(".play"), slider = find("input"), counter = find(".counter");
    const {n, fps, count, time, limit, outlines} = config;
    const colors = Uint8Array.from(config.colors);
    let globe;
    try {
        globe = renderer(canvas, n, colors);
    } catch (error) {
        find(".qf").textContent = error.message;
        return;
    }

    const legend = find(".legend canvas").getContext("2d");
    legend.putImageData(new ImageData(new Uint8ClampedArray(colors), 256, 1), 0, 0);
    const label = x => Number(x.toPrecision(4)).toString();
    find(".values span:first-child").textContent = label(-limit);
    find(".values span:last-child").textContent = label(limit);

    const initialZoom = 0.94;
    let view = new DOMMatrix(), zoom = initialZoom;
    function redraw() {
        globe.draw(view, zoom);
        if (outlines.length) drawOutlines(overlay, outlines, view, zoom);
    }
    const resize = new ResizeObserver(() => {
        const side = Math.round(stage.clientWidth * Math.min(devicePixelRatio, 2));
        if (!side) return;
        canvas.width = canvas.height = overlay.width = overlay.height = side;
        redraw();
    });
    resize.observe(stage);

    const frameSize = n * (2*n - 1);
    let frame = 0, animation;
    slider.max = count - 1;
    slider.disabled = play.disabled = count === 1;
    function show(index) {
        frame = index;
        globe.upload(frames.subarray(frame * frameSize, (frame + 1) * frameSize));
        globe.draw(view, zoom);
        slider.value = frame;
        counter.textContent = (frame + 1) + " / " + count;
        find("strong").textContent = time ? "t = " + Number(time[frame].toPrecision(6)) : "QuFlow";
    }
    show(0);

    function pause() {
        cancelAnimationFrame(animation);
        animation = undefined;
        play.textContent = "Play";
    }
    play.onclick = () => {
        if (animation !== undefined) return pause();
        play.textContent = "Pause";
        const start = performance.now(), first = frame;
        function tick(now) {
            const elapsed = Math.max(0, now - start);
            const next = (first + Math.floor(elapsed * fps / 1000)) % count;
            if (frame !== next) show(next);
            animation = requestAnimationFrame(tick);
        }
        animation = requestAnimationFrame(tick);
    };
    slider.oninput = () => {
        pause();
        show(Number(slider.value));
    };
    find(".reset").onclick = () => {
        view = new DOMMatrix();
        zoom = initialZoom;
        redraw();
    };
    // Arcball rotation keeps the point underneath the pointer during a drag.
    function project(event) {
        const rect = stage.getBoundingClientRect();
        const x = (2 * (event.clientX - rect.left) / rect.width - 1) / zoom;
        const y = (1 - 2 * (event.clientY - rect.top) / rect.height) / zoom;
        const length = Math.max(1, Math.hypot(x, y));
        return [x/length, y/length, Math.sqrt(Math.max(0, 1 - x*x - y*y))];
    }
    let previous;
    stage.onpointerdown = event => {
        if (event.button !== 0 || !event.isPrimary) return;
        stage.setPointerCapture(event.pointerId);
        previous = project(event);
    };
    stage.onpointermove = event => {
        if (!event.isPrimary || !stage.hasPointerCapture(event.pointerId)) return;
        const [a, b, c] = previous, [x, y, z] = project(event);
        const axis = [b*z-c*y, c*x-a*z, a*y-b*x];
        const angle = Math.atan2(Math.hypot(...axis), a*x+b*y+c*z);
        view = new DOMMatrix().rotateAxisAngle(...axis, angle * 180/Math.PI).multiply(view);
        previous = [x, y, z];
        redraw();
    };
    stage.addEventListener("wheel", event => {
        event.preventDefault();
        const delta = event.deltaY * (event.deltaMode === 1 ? 16 : 1);
        zoom = Math.min(4, Math.max(0.55, zoom * Math.exp(-delta * 0.0015)));
        redraw();
    }, {passive:false});

    return () => {
        pause();
        resize.disconnect();
        globe.dispose();
        el.replaceChildren();
    };
}

export default {
    render({model, el}) {
        const data = model.get("frames");
        return mount(el, model.get("config"), new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
    },
};
