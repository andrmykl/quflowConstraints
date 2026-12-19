// The notebook and standalone page share the same renderer and controls.
const template = `
<style>
  .qf {
    box-sizing:border-box; width:100%; margin:auto;
    background:#f8fafc; color:#192b41; border:1px solid #dae2eb; border-radius:14px;
    container-type:inline-size; overflow:hidden;
    font:14px/1.4 system-ui,sans-serif; font-variant-numeric:tabular-nums;
  }
  .qf * {box-sizing:border-box}
  .qf .layout {display:grid; grid-template-columns:minmax(0, 1fr); align-items:center}
  .qf .row {display:flex; align-items:center; gap:12px}
  .qf .controls {
    display:grid; align-items:center; grid-template-columns:minmax(0,1fr) clamp(274px,40%,340px);
    gap:12px 24px; padding:14px 18px; background:white; border-top:1px solid #dae2eb;
  }
  .qf .readout {justify-content:space-between; flex-wrap:wrap; gap:4px 12px}
  .qf .readout strong {font:600 17px ui-monospace,monospace}
  .qf .actions {gap:8px; flex-wrap:wrap; justify-content:center}
  .qf button {
    cursor:pointer; border:1px solid #cad6e3; color:inherit; background:white;
    border-radius:7px; font:500 15px system-ui,sans-serif; padding:9px 16px;
  }
  .qf button:hover {background:#edf2f7}
  .qf button:disabled {opacity:.55; cursor:default}
  .qf .lighting {display:flex; align-items:center; gap:8px}
  .qf .lighting::after {
    content:""; width:30px; height:18px; border-radius:10px;
    background:radial-gradient(circle at 9px center, white 5.5px, transparent 6.5px) #7b8a9d;
  }
  .qf .lighting[aria-pressed="true"]::after {
    background:radial-gradient(circle at 21px center, white 5.5px, transparent 6.5px) #215782;
  }
  .qf .play {min-width:80px; border-color:#153e63; background:#153e63; color:white}
  .qf .play:hover {background:#215782}
  .qf input {width:100%; min-width:40px; margin:0; cursor:pointer; accent-color:#215782}
  .qf .stage {
    position:relative; width:100%; aspect-ratio:1;
    max-height:min(var(--globe-size), max(420px, 100vh - 210px));
    cursor:grab; touch-action:none; user-select:none;
  }
  .qf .stage:active {cursor:grabbing}
  .qf .stage canvas {position:absolute; inset:0; width:100%; height:100%}
  .qf .legend {min-width:0}
  .qf .legend canvas {width:100%; display:block; height:12px; border-radius:2px}
  .qf .values {justify-content:space-between}
  .qf .values span {flex:1}
  .qf .values span:last-child {text-align:right}
  .qf .values span:nth-child(2) {text-align:center}
  .qf .hint {color:#52657a; text-align:center; font-size:13px}
  .qf .counter {white-space:nowrap; color:#52657a}
  .qf .transport {grid-column:1/-1}
  @container (width < 600px) {
    .qf .controls {grid-template-columns:minmax(0,1fr); padding:12px; gap:10px}
    .qf .actions {order:1}
    .qf .hint {order:2}
    .qf button {font-size:14px; padding:7px 12px}
  }
  @container (600px <= width < 920px) {
    .qf .stage {max-height:min(var(--globe-size), max(420px, 100vh - 132px))}
    .qf .transport {grid-column:auto}
    .qf .hint {display:none}
  }
  @container (min-width:920px) {
    .qf .layout {grid-template-columns:minmax(0,1fr) clamp(244px,24%,304px)}
    .qf .stage {max-height:min(var(--globe-size), max(480px, 86vh))}
    .qf .controls {
      grid-template-columns:minmax(0,1fr); gap:20px; align-self:stretch;
      align-content:center; padding:24px 20px; border-top:0; border-left:1px solid #dae2eb;
    }
    .qf .readout strong {font-size:20px}
    .qf .transport {flex-direction:column-reverse; gap:18px}
    .qf .actions {order:1; flex-direction:column; gap:12px}
    .qf .controls button {width:100%; justify-content:center}
    .qf .legend {border-block:1px solid #dae2eb; padding:24px 0; margin:4px 0}
    .qf .hint {order:2}
  }
</style>
<div class="qf">
  <div class="layout">
    <div class="stage" title="Drag to rotate · Scroll to zoom">
      <canvas aria-label="Draggable simulation sphere"></canvas>
      <canvas aria-hidden="true"></canvas>
    </div>
    <div class="controls">
      <div class="row readout">
        <strong></strong>
        <span class="counter"></span>
      </div>
      <div class="row actions">
        <button type="button" class="lighting" title="Turn off for unshaded field colors">3D lighting</button>
        <button type="button" class="reset">Reset view</button>
      </div>
      <div class="row transport">
        <button type="button" class="play">Play</button>
        <input type="range" min="0" value="0" step="1" aria-label="Simulation frame">
      </div>
      <div class="legend">
        <canvas width="256" height="1" aria-label="Field color scale"></canvas>
        <div class="values row"><span></span><span>0</span><span></span></div>
      </div>
      <div class="hint">Drag to rotate · Scroll to zoom</div>
    </div>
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
uniform vec2 scale;
uniform float pole;
uniform bool lighting;
const float PI = 3.141592653589793;

// Light the surface in camera coordinates, independently of the field's rotation.
vec3 illuminate(vec3 rgb, vec3 normal) {
    vec3 light = normalize(vec3(-0.62, 0.78, 0.75));
    vec3 halfVector = normalize(light + vec3(0.0, 0.0, 1.0));
    float diffuse = smoothstep(-0.55, 0.95, dot(normal, light));
    float specular = pow(max(dot(normal, halfVector), 0.0), 65.0);
    float rim = pow(1.0 - normal.z, 3.0);
    vec3 shaded = rgb * mix(vec3(0.57, 0.62, 0.69), vec3(1.0), diffuse);
    vec3 surface = mix(shaded, vec3(1.0), 0.42 * specular);
    return mix(surface, vec3(0.67, 0.77, 0.86), 0.55 * rim);
}

void main() {
    vec2 xy = position * scale;
    float radius = length(xy);
    float pixel = fwidth(radius);
    // A soft contact shadow follows the projected radius as the user zooms.
    vec2 offset = (xy - vec2(0.075, -0.997)) / vec2(0.44, 0.032);
    float shadow = lighting ? 0.28 * exp(-dot(offset, offset)) : 0.0;
    if (radius >= 1.0) {
        color = vec4(0.08, 0.15, 0.24, shadow);
        return;
    }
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
    color = vec4(lighting ? illuminate(rgb, normal) : rgb, mix(shadow, 1.0, alpha));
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
    const view = uniform("view"), scale = uniform("scale"), pole = uniform("pole");
    const lighting = uniform("lighting");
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
        setLighting(enabled) {
            gl.uniform1i(lighting, enabled);
        },
        upload(data) {
            gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, n, gl.RED, gl.UNSIGNED_BYTE, data);
            gl.uniform1f(pole, data.subarray(0, width).reduce((a, b) => a + b, 0) / (255 * width));
        },
        draw(rotation, zoom) {
            gl.viewport(0, 0, canvas.width, canvas.height);
            gl.uniformMatrix4fv(view, false, rotation.toFloat32Array());
            // Use the same pixel radius on both axes of the rectangular canvas.
            const diameter = Math.min(canvas.width, canvas.height) * zoom;
            gl.uniform2f(scale, canvas.width / diameter, canvas.height / diameter);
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
    const cx = canvas.width / 2, cy = canvas.height / 2;
    const radius = Math.min(cx, cy) * zoom;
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
                const u = cx + radius * (last.x + t * (point.x - last.x));
                const v = cy - radius * (last.y + t * (point.y - last.y));
                if (last.z < 0) ctx.moveTo(u, v);
                else ctx.lineTo(u, v);
            }
            if (point.z >= 0) {
                const u = cx + radius * point.x, v = cy - radius * point.y;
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
    find(".qf").style.maxWidth = config.width + "px";
    stage.style.setProperty("--globe-size", config.globe_size + "px");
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
    const lighting = find(".lighting");
    function setLighting(enabled) {
        lighting.setAttribute("aria-pressed", String(enabled));
        globe.setLighting(enabled);
    }
    setLighting(config.lighting);
    lighting.onclick = () => {
        setLighting(lighting.getAttribute("aria-pressed") !== "true");
        globe.draw(view, zoom);
    };
    function redraw() {
        globe.draw(view, zoom);
        if (outlines.length) drawOutlines(overlay, outlines, view, zoom);
    }
    const resize = new ResizeObserver(([entry]) => {
        const ratio = Math.min(devicePixelRatio, 2);
        const width = Math.round(entry.contentRect.width * ratio);
        const height = Math.round(entry.contentRect.height * ratio);
        if (!width || !height) return;
        canvas.width = overlay.width = width;
        canvas.height = overlay.height = height;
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
        const radius = Math.min(rect.width, rect.height) * zoom / 2;
        const x = (event.clientX - rect.left - rect.width / 2) / radius;
        const y = (rect.top + rect.height / 2 - event.clientY) / radius;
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
