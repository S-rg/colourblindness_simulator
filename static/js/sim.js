let selectedFile = null;
  let allProfiles = [];
  let currentMode = 'image';
  let cameraStream = null;
  let cameraAnimFrameId = null;
  let currentFacingMode = 'environment';
  let webglCtx = null;

  // Simulation params come from the server (/api/simulation_params) so the live camera
  // and uploaded images use exactly the same model. Form:
  //   H = dot(sep_normal, rgb) >= 0 ? h1 : h2;  out = mix * H*rgb + (1 - mix) * rgb
  const IDENTITY = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  let currentParams = { h1: IDENTITY, h2: IDENTITY, sep_normal: [0, 0, 0], mix: 1.0 };
  let paramsRequestId = 0;

  // DOM elements
  const shell             = document.querySelector('.shell');
  const sidebarToggle     = document.getElementById('sidebar-toggle');
  const slider            = document.getElementById('severity');
  const sevVal            = document.getElementById('sev-val');
  const profileSelect     = document.getElementById('profile-select');
  const profileBadge      = document.getElementById('profile-badge');
  const manualControls    = document.getElementById('manual-controls');
  const sevContainer      = document.getElementById('severity-container');
  const tabImage          = document.getElementById('tab-image');
  const tabCamera         = document.getElementById('tab-camera');
  const camSubctrl        = document.getElementById('camera-subcontrols');
  const flipCamBtn        = document.getElementById('flip-camera-btn');
  const dropZone          = document.getElementById('drop-zone');
  const fileInput         = document.getElementById('file-input');
  const simBtn            = document.getElementById('sim-btn');
  const origPlaceholder   = document.getElementById('orig-placeholder');
  const origImg           = document.getElementById('orig-img');
  const cameraRawVideo    = document.getElementById('camera-raw');
  const simPlaceholder    = document.getElementById('sim-placeholder');
  const simImg            = document.getElementById('sim-img');
  const cameraSimCanvas   = document.getElementById('camera-sim');
  const badgeOrig         = document.getElementById('badge-orig');
  const badgeSim          = document.getElementById('badge-sim');

  async function updateCurrentSimulationMatrix() {
    if (!profileSelect) return;
    const query = new URLSearchParams();
    if (profileSelect.value) {
      query.set('profile', profileSelect.value);
    } else {
      const checkedBtn = document.querySelector('input[name=cbtype]:checked');
      query.set('type', checkedBtn ? checkedBtn.value : 'deuteranopia');
      query.set('severity', slider ? slider.value : '100');
    }
    // Slider drags fire many requests; only the latest response is applied.
    const requestId = ++paramsRequestId;
    try {
      const res = await fetch('/api/simulation_params?' + query.toString());
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'HTTP ' + res.status);
      if (requestId === paramsRequestId) currentParams = data;
    } catch (e) {
      console.error('Failed to load simulation params:', e);
    }
  }

  function updateSlider() {
    const v = slider.value;
    sevVal.textContent = v + '%';
    slider.style.background =
      `linear-gradient(90deg, var(--accent) ${v}%, var(--border) ${v}%)`;
    updateCurrentSimulationMatrix();
  }

  async function loadProfiles() {
    try {
      const res = await fetch('/api/profiles');
      if (!res.ok) throw new Error('HTTP ' + res.status);
      allProfiles = await res.json();

      const userProfiles = allProfiles.filter(p => !p.is_preset);
      const presets = allProfiles.filter(p => p.is_preset);

      profileSelect.innerHTML = '<option value="">Manual</option>';

      if (userProfiles.length > 0) {
        const uGroup = document.createElement('optgroup');
        uGroup.label = 'Saved Profiles';
        userProfiles.forEach(p => {
          const opt = document.createElement('option');
          opt.value = p.profile_name;
          opt.textContent = p.display_name;
          uGroup.appendChild(opt);
        });
        profileSelect.appendChild(uGroup);
      }

      if (presets.length > 0) {
        const pGroup = document.createElement('optgroup');
        pGroup.label = 'Presets';
        presets.forEach(p => {
          const opt = document.createElement('option');
          opt.value = p.profile_name;
          opt.textContent = p.display_name;
          pGroup.appendChild(opt);
        });
        profileSelect.appendChild(pGroup);
      }

      const urlParams = new URLSearchParams(window.location.search);
      const targetProf = urlParams.get('profile');
      if (targetProf) {
        profileSelect.value = targetProf;
        onProfileChange();
      }
    } catch (e) {
      console.error('Failed to load profiles:', e);
    }
  }

  function onProfileChange() {
    const val = profileSelect.value;
    if (!val) {
      profileBadge.style.display = 'none';
      manualControls.style.opacity = '1';
      manualControls.style.pointerEvents = 'auto';
      sevContainer.style.opacity = '1';
      sevContainer.style.pointerEvents = 'auto';
    } else {
      const prof = allProfiles.find(p => p.profile_name === val);
      if (prof) {
        profileBadge.style.display = 'block';
        const title = document.createElement('strong');
        title.textContent = prof.display_name;
        const notes = document.createElement('span');
        notes.textContent = prof.notes || 'Custom calibrated profile.';
        profileBadge.replaceChildren(title, document.createElement('br'), notes);
        manualControls.style.opacity = '0.35';
        manualControls.style.pointerEvents = 'none';
        sevContainer.style.opacity = '0.35';
        sevContainer.style.pointerEvents = 'none';
      }
    }
    updateCurrentSimulationMatrix();
  }

  function switchMode(mode) {
    if (currentMode === mode) return;
    currentMode = mode;

    if (mode === 'image') {
      tabImage.classList.add('active');
      tabCamera.classList.remove('active');
      camSubctrl.style.display = 'none';

      stopCameraStream();

      cameraRawVideo.style.display = 'none';
      cameraSimCanvas.style.display = 'none';

      badgeOrig.textContent = 'Original';
      badgeSim.textContent = 'Simulated';

      if (selectedFile) {
        origImg.style.display = 'block';
        origPlaceholder.style.display = 'none';
      } else {
        origPlaceholder.style.display = 'flex';
      }

      if (simImg.src && simImg.style.display === 'block') {
        simPlaceholder.style.display = 'none';
      } else {
        simPlaceholder.style.display = 'flex';
      }

      simBtn.disabled = !selectedFile;
      simBtn.querySelector('.btn-text').textContent = 'Simulate';
      dropZone.style.cursor = 'pointer';

    } else {
      tabCamera.classList.add('active');
      tabImage.classList.remove('active');
      camSubctrl.style.display = 'flex';

      origPlaceholder.style.display = 'none';
      origImg.style.display = 'none';
      simPlaceholder.style.display = 'none';
      simImg.style.display = 'none';

      cameraRawVideo.style.display = 'block';
      cameraSimCanvas.style.display = 'block';

      badgeOrig.textContent = 'Camera (Original)';
      badgeSim.textContent = 'Camera (Simulated)';

      simBtn.disabled = true;
      simBtn.querySelector('.btn-text').textContent = 'Live camera active';
      dropZone.style.cursor = 'default';

      updateCurrentSimulationMatrix();
      startCameraStream();
    }
  }

  async function startCameraStream() {
    stopCameraStream();

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      alert('Camera access is not supported by your browser or environment.');
      switchMode('image');
      return;
    }

    try {
      let stream = null;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: currentFacingMode },
            width: { ideal: 1280 },
            height: { ideal: 720 }
          },
          audio: false
        });
      } catch (firstErr) {
        stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      }

      cameraStream = stream;
      cameraRawVideo.srcObject = cameraStream;
      await cameraRawVideo.play();

      if (!webglCtx) {
        webglCtx = initWebGL(cameraSimCanvas);
      }

      renderLiveCameraLoop();

    } catch (err) {
      console.error('Camera access error:', err);
      alert('Unable to access camera: ' + err.message);
      switchMode('image');
    }
  }

  function stopCameraStream() {
    if (cameraAnimFrameId) {
      cancelAnimationFrame(cameraAnimFrameId);
      cameraAnimFrameId = null;
    }
    if (cameraStream) {
      cameraStream.getTracks().forEach(track => track.stop());
      cameraStream = null;
    }
    if (cameraRawVideo.srcObject) {
      cameraRawVideo.srcObject = null;
    }
  }

  // WebGL real-time processing
  function initWebGL(canvas) {
    const gl = canvas.getContext('webgl', { premultipliedAlpha: false, alpha: false }) ||
               canvas.getContext('experimental-webgl');
    if (!gl) return null;

    const vsSource = `
      attribute vec2 a_position;
      varying vec2 v_texCoord;
      void main() {
        gl_Position = vec4(a_position, 0.0, 1.0);
        v_texCoord = vec2((a_position.x + 1.0) * 0.5, (1.0 - a_position.y) * 0.5);
      }
    `;

    const fsSource = `
      #ifdef GL_FRAGMENT_PRECISION_HIGH
      precision highp float;
      #else
      precision mediump float;
      #endif
      uniform sampler2D u_image;
      uniform mat3 u_h1;
      uniform mat3 u_h2;
      uniform vec3 u_sep_normal;
      uniform float u_mix;
      varying vec2 v_texCoord;

      vec3 srgbToLinear(vec3 c) {
        return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c));
      }

      vec3 linearToSrgb(vec3 c) {
        c = clamp(c, 0.0, 1.0);
        return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
      }

      void main() {
        vec4 color = texture2D(u_image, v_texCoord);
        vec3 lin = srgbToLinear(color.rgb);
        vec3 projected = dot(u_sep_normal, lin) >= 0.0 ? u_h1 * lin : u_h2 * lin;
        vec3 simLin = mix(lin, projected, u_mix);
        vec3 simSrgb = linearToSrgb(simLin);
        gl_FragColor = vec4(clamp(simSrgb, 0.0, 1.0), 1.0);
      }
    `;

    function compileShader(type, src) {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
        console.error(gl.getShaderInfoLog(s));
        gl.deleteShader(s);
        return null;
      }
      return s;
    }

    const vs = compileShader(gl.VERTEX_SHADER, vsSource);
    const fs = compileShader(gl.FRAGMENT_SHADER, fsSource);
    const program = gl.createProgram();
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);

    const posAttr    = gl.getAttribLocation(program, 'a_position');
    const uniforms = {
      h1: gl.getUniformLocation(program, 'u_h1'),
      h2: gl.getUniformLocation(program, 'u_h2'),
      sepNormal: gl.getUniformLocation(program, 'u_sep_normal'),
      mix: gl.getUniformLocation(program, 'u_mix'),
    };

    const posBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
      -1.0, -1.0,
       1.0, -1.0,
      -1.0,  1.0,
      -1.0,  1.0,
       1.0, -1.0,
       1.0,  1.0,
    ]), gl.STATIC_DRAW);

    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

    return { gl, program, posAttr, posBuffer, uniforms, texture };
  }

  function renderLiveCameraLoop() {
    if (currentMode !== 'camera' || !cameraStream) return;

    if (cameraRawVideo.readyState >= cameraRawVideo.HAVE_CURRENT_DATA) {
      const vWidth  = cameraRawVideo.videoWidth  || 640;
      const vHeight = cameraRawVideo.videoHeight || 480;

      if (cameraSimCanvas.width !== vWidth || cameraSimCanvas.height !== vHeight) {
        cameraSimCanvas.width  = vWidth;
        cameraSimCanvas.height = vHeight;
        if (webglCtx) {
          webglCtx.gl.viewport(0, 0, vWidth, vHeight);
        }
      }

      if (webglCtx) {
        const { gl, program, posAttr, posBuffer, uniforms, texture } = webglCtx;
        gl.useProgram(program);

        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, cameraRawVideo);

        // GLSL mat3 is column-major: transpose the row-major matrices from the server.
        const toGl = m => new Float32Array([
          m[0][0], m[1][0], m[2][0],
          m[0][1], m[1][1], m[2][1],
          m[0][2], m[1][2], m[2][2]
        ]);
        gl.uniformMatrix3fv(uniforms.h1, false, toGl(currentParams.h1));
        gl.uniformMatrix3fv(uniforms.h2, false, toGl(currentParams.h2));
        gl.uniform3fv(uniforms.sepNormal, new Float32Array(currentParams.sep_normal));
        gl.uniform1f(uniforms.mix, currentParams.mix);

        gl.bindBuffer(gl.ARRAY_BUFFER, posBuffer);
        gl.enableVertexAttribArray(posAttr);
        gl.vertexAttribPointer(posAttr, 2, gl.FLOAT, false, 0, 0);

        gl.drawArrays(gl.TRIANGLES, 0, 6);
      }
    }

    cameraAnimFrameId = requestAnimationFrame(renderLiveCameraLoop);
  }

  // Image upload handlers
  dropZone.addEventListener('click', () => {
    if (currentMode === 'image') fileInput.click();
  });
  fileInput.addEventListener('change', e => handleFile(e.target.files[0]));

  dropZone.addEventListener('dragover', e => {
    if (currentMode !== 'image') return;
    e.preventDefault();
  });
  dropZone.addEventListener('drop', e => {
    if (currentMode !== 'image') return;
    e.preventDefault();
    if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
  });

  function handleFile(file) {
    if (!file) return;
    selectedFile = file;

    const dt = new DataTransfer();
    dt.items.add(file);
    fileInput.files = dt.files;

    const reader = new FileReader();
    reader.onload = ev => {
      origImg.src = ev.target.result;
      origImg.style.display = 'block';
      origPlaceholder.style.display = 'none';
    };
    reader.readAsDataURL(file);
    simBtn.disabled = false;
  }

  simBtn.addEventListener('click', async () => {
    if (currentMode !== 'image' || !selectedFile) return;

    simBtn.disabled = true;

    const formData = new FormData();
    formData.append('image', fileInput.files[0]);

    const activeProfile = profileSelect.value;
    if (activeProfile) {
      formData.append('profile', activeProfile);
    } else {
      const chosenType = document.querySelector('input[name=cbtype]:checked').value;
      formData.append('type', chosenType);
      formData.append('severity', slider.value);
    }

    try {
      const res = await fetch('/simulate', { method: 'POST', body: formData });
      if (!res.ok) {
        const errJson = await res.json().catch(() => ({ error: `Server error ${res.status}` }));
        throw new Error(errJson.error || `HTTP ${res.status}`);
      }

      const blob = await res.blob();
      const url  = URL.createObjectURL(blob);

      simImg.src = url;
      simImg.style.display = 'block';
      simPlaceholder.style.display = 'none';

    } catch (err) {
      alert('Error: ' + err.message);
    } finally {
      simBtn.disabled = false;
    }
  });

  sidebarToggle.addEventListener('click', () => {
    shell.classList.toggle('collapsed');
  });

  document.querySelectorAll('.type-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.type-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      btn.querySelector('input').checked = true;
      updateCurrentSimulationMatrix();
    });
  });

  tabImage.addEventListener('click', () => switchMode('image'));
  tabCamera.addEventListener('click', () => switchMode('camera'));
  flipCamBtn.addEventListener('click', () => {
    currentFacingMode = (currentFacingMode === 'environment') ? 'user' : 'environment';
    startCameraStream();
  });

  slider.addEventListener('input', updateSlider);
  profileSelect.addEventListener('change', onProfileChange);

  updateSlider();
  loadProfiles();
