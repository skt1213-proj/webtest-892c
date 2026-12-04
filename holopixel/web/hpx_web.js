// HoloPixel Web プレイヤー（WebGL2）
// .hpx の mobile プロファイル（mobile/hpx.mp4 または mobile/still.webp）を読み、
// 視点の 3D 位置 [m]（窓座標）から見た 1 枚を描く。計算は td/hpx_player.glsl と同じ。
// 1 フレームは [カラー | 深度 | アルファ] を横に並べたもの（docs/SPEC_v0.md 9 章）。

const VS = `#version 300 es
in vec2 aPos; out vec2 vUV;
void main(){ vUV = aPos * 0.5 + 0.5; gl_Position = vec4(aPos, 0.0, 1.0); }`;

const FS = `#version 300 es
precision highp float;
in vec2 vUV; out vec4 fragColor;
uniform sampler2D uTex;
uniform vec3 uCam;     // 視点の位置（窓座標系）[m]
uniform vec4 uWin;     // 窓の中心 xy, 幅・高さ [m]
uniform vec4 uRef;     // 基準カメラ位置 xyz, tan(fovY/2)
uniform mat3 uRefR;    // 窓座標の向き → 基準カメラの座標（目線モードでフレームごとに変わる。通常は単位行列）
uniform vec4 uAtlas;   // cols, rows, レイヤー数, タイルのアスペクト比
uniform vec4 uMarch;   // ステップ数, near, far, 厚み判定
uniform vec2 uBins[8]; // 各レイヤーの (zNear, zFar)
uniform vec2 uTexel;   // アトラス 1 枚の 1 画素の大きさ（0〜1）
uniform vec3 uBg;

// タイル内 uv → テクスチャ座標。region 0 = カラー, 1 = 深度, 2 = アルファ
vec2 tileUV(int i, vec2 uv, float region){
	vec2 grid = uAtlas.xy;
	uv = clamp(uv, 0.5 * uTexel * grid, 1.0 - 0.5 * uTexel * grid);
	float c = mod(float(i), grid.x), r = floor(float(i) / grid.x);
	vec2 a = vec2((c + uv.x) / grid.x, 1.0 - (r + 1.0 - uv.y) / grid.y);
	return vec2((region + a.x) / 3.0, a.y);
}
vec3 toRef(vec3 p){
	vec3 q = uRefR * (p - uRef.xyz);
	return vec3(q.xy / q.z / (uRef.w * vec2(uAtlas.w, 1.0)) * 0.5 + 0.5, q.z);
}
bool inside(vec2 uv){ return all(greaterThanEqual(uv, vec2(0.0))) && all(lessThanEqual(uv, vec2(1.0))); }
float layerZ(int i, vec2 uv){
	float d = texture(uTex, tileUV(i, uv, 1.0)).g;   // レイヤーごとの正規化逆深度
	vec2 b = uBins[i];
	return 1.0 / mix(1.0 / b.y, 1.0 / b.x, d);
}
void main(){
	vec3 W = vec3(uWin.xy + (vUV - 0.5) * uWin.zw, 0.0);
	vec3 dir = W - uCam;
	vec4 acc = vec4(0.0);
	int K = int(uAtlas.z), N = int(uMarch.x);
	// 基準カメラの奥行き方向。視線上の点の奥行き = c0 + s * dz
	vec3 r3 = vec3(uRefR[0][2], uRefR[1][2], uRefR[2][2]);
	float c0 = dot(r3, uCam - uRef.xyz), dz = dot(r3, dir);
	if (dz > 1e-4) {
		for (int i = 0; i < 8; i++) {
			if (i >= K || acc.a >= 0.995) break;
			bool last = (i == K - 1);
			vec2 bin = uBins[i];
			if (!last && bin.y < bin.x * 1.01) continue;   // 空の層（すき間が足りず幅 0 で置いた層）は飛ばす
			float z0 = max(bin.x * 0.9, uMarch.y);
			float z1 = last ? uMarch.z * 1.01 : bin.y * 1.1;
			float prevS = -1.0, hitS = -1.0;
			for (int n = 0; n <= N; n++) {
				float z = 1.0 / mix(1.0 / z0, 1.0 / z1, float(n) / float(N));
				float s = (z - c0) / dz;
				if (s <= 0.0) continue;
				vec3 r = toRef(uCam + s * dir);
				if (!inside(r.xy)) { prevS = -1.0; continue; }
				if (r.z >= layerZ(i, r.xy)) {
					float a = prevS > 0.0 ? prevS : s, b = s;
					for (int k = 0; k < 6; k++) {
						float m = 0.5 * (a + b);
						vec3 rm = toRef(uCam + m * dir);
						if (rm.z >= layerZ(i, rm.xy)) b = m; else a = m;
					}
					vec3 rh = toRef(uCam + b * dir);
					float zh = layerZ(i, rh.xy);
					if (last || rh.z - zh < zh * uMarch.w) hitS = b;
					break;
				}
				prevS = s;
			}
			if (hitS > 0.0) {
				vec3 rh = toRef(uCam + hitS * dir);
				vec3 col = texture(uTex, tileUV(i, rh.xy, 0.0)).rgb;
				float al = texture(uTex, tileUV(i, rh.xy, 2.0)).g;
				acc.rgb += (1.0 - acc.a) * al * col;
				acc.a += (1.0 - acc.a) * al;
			}
		}
	}
	fragColor = vec4(acc.rgb + (1.0 - acc.a) * uBg, 1.0);
}`;

export class HoloPixelPlayer {
	constructor(canvas) {
		this.canvas = canvas;
		const gl = canvas.getContext('webgl2', { antialias: false, preserveDrawingBuffer: true });
		if (!gl) throw new Error('WebGL2 が使えません');
		this.gl = gl;
		this.prog = this._program(VS, FS);
		const buf = gl.createBuffer();
		gl.bindBuffer(gl.ARRAY_BUFFER, buf);
		gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
		const loc = gl.getAttribLocation(this.prog, 'aPos');
		gl.enableVertexAttribArray(loc);
		gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
		this.tex = gl.createTexture();
		gl.bindTexture(gl.TEXTURE_2D, this.tex);
		for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
			[gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
		this.u = {};
		for (const n of ['uTex', 'uCam', 'uWin', 'uRef', 'uRefR', 'uAtlas', 'uMarch', 'uBins', 'uTexel', 'uBg'])
			this.u[n] = gl.getUniformLocation(this.prog, n);
		this.cam = [0, 0, -3];
		this.steps = 64;
		this.thickness = 0.15;
		this.ready = false;
	}

	_program(vs, fs) {
		const gl = this.gl;
		const sh = (type, src) => {
			const s = gl.createShader(type);
			gl.shaderSource(s, src); gl.compileShader(s);
			if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
			return s;
		};
		const p = gl.createProgram();
		gl.attachShader(p, sh(gl.VERTEX_SHADER, vs));
		gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs));
		gl.linkProgram(p);
		if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
		return p;
	}

	// .hpx フォルダの URL を読む。preferStill = true なら静止画（still.webp）を使う
	async load(base, preferStill = false) {
		const token = this._token = (this._token || 0) + 1;   // 連続で切り替えたとき、古い読み込みを捨てる
		base = base.replace(/\/$/, '');
		// manifest は毎回サーバーに更新を確かめる（GitHub Pages は 10 分キャッシュするため。変わっていなければ 304 で軽い）
		const m = await (await this._fetch(base + '/manifest.json', { cache: 'no-cache' })).json();
		if (!m.mobile) throw new Error('mobile プロファイルがありません（tools/hpx_pack.py --profiles mobile）');
		const still = () => this._image(base + '/' + m.mobile.still);
		let source = null, note = '';
		if (!preferStill) {
			// サーバーが一時的に失敗する（GitHub Pages の 503 など）ことがあるので、読み込みの失敗は 2 回までやり直す。
			// 時間切れ（iPhone が再生を始めない）はやり直さず、すぐ静止画にする
			const video = base + '/' + m.mobile.video;
			for (let attempt = 0; attempt < 3 && !source; attempt++) {
				if (attempt) await new Promise(r => setTimeout(r, 1000 * attempt));
				if (token !== this._token) return null;
				let url = attempt ? `${video}?retry=${attempt}` : video;   // 失敗した応答をキャッシュから使わないように
				try {
					// 目線モードは好きなフレームへ飛ぶので、動画を丸ごと読み込んでから使う（途中読み出しに対応しないサーバーでも飛べる）
					if (m.views) url = URL.createObjectURL(await (await this._fetch(url, {}, 1)).blob());
					source = await this._video(url);
				} catch (e) {
					note = e.message;
					if (e.timeout) break;
				}
			}
			if (source) note = '';   // やり直しで読めたら、途中の失敗は表示しない
		}
		if (!source) source = await still();
		if (token !== this._token) { this._release(source); return null; }
		// 新しい素材がそろってから差し替える（読み込み中も前のシーンを描き続ける）
		this._release(this.source);
		this.m = m;
		this.source = source;
		this.isVideo = source instanceof HTMLVideoElement;
		this.video = this.isVideo ? source : null;
		this.note = note;   // 動画をあきらめて静止画にした理由
		this.cam = m.refCamera.position.slice();
		// 目線モード：見る角度に最も近いカメラで撮ったフレームを選んで表示する（tools/hpx_gaze.py）
		this.views = m.views && m.views.mode === 'gaze' ? m.views : null;
		this.shown = -1; this.pending = -1; this.seeking = false; this.dirty = true;
		if (this.views) {
			const t = this.views.target;
			this.viewAngles = this.views.cameras.map(c => Math.atan2(c.position[0] - t[0], t[2] - c.position[2]));
			if (this.isVideo) {
				const v = this.video;
				v.loop = false; v.pause();
				v.addEventListener('seeked', () => { this.seeking = false; this.shown = this.pending; this.dirty = true; });
			} else this.shown = m.mobile.stillFrame ?? this.views.centerView ?? 0;
		}
		this.ready = true;
		if (!this.views) this._upload();
		return m;
	}

	// fetch して、失敗（通信エラー・200 番台以外）なら少し待ってやり直す
	async _fetch(url, opts = {}, tries = 3) {
		for (let i = 0; ; i++) {
			try {
				const r = await fetch(url, opts);
				if (r.ok) return r;
				if (i + 1 >= tries) throw new Error(`読み込めません（${r.status}）: ${url}`);
			} catch (e) {
				if (i + 1 >= tries) throw e;
			}
			await new Promise(res => setTimeout(res, 1000 * (i + 1)));
		}
	}

	// iPhone は同時に持てる動画の数が限られるので、使い終わった動画は必ず手放す
	_release(src) {
		if (!(src instanceof HTMLVideoElement)) return;
		src.pause();
		if (src.src.startsWith('blob:')) URL.revokeObjectURL(src.src);
		src.removeAttribute('src');
		src.load();
		src.remove();
	}

	// iPhone の Safari は、再生を始めるまで動画を読み込まないことがある。
	// そのため play() で読み込みを始め、一定時間で読めなければ失敗として静止画に切り替える
	_video(url, timeoutMs = 8000) {
		return new Promise((resolve, reject) => {
			const v = document.createElement('video');
			Object.assign(v, { muted: true, defaultMuted: true, loop: true, playsInline: true, crossOrigin: 'anonymous', preload: 'auto' });
			v.setAttribute('muted', '');
			v.setAttribute('playsinline', '');
			// 画面外に置く（DOM に無い動画はフレームが更新されない環境がある）
			v.style.cssText = 'position:fixed;left:-10px;top:-10px;width:2px;height:2px;opacity:0;pointer-events:none';
			document.body.appendChild(v);
			let done = false;
			const finish = ok => {
				if (done) return;
				done = true;
				clearTimeout(timer);
				if (ok) resolve(v);
				else {
					this._release(v);
					const e = new Error('動画を再生できませんでした（静止画で表示しています）');
					e.timeout = timedOut;
					reject(e);
				}
			};
			let timedOut = false;
			const timer = setTimeout(() => { timedOut = true; finish(false); }, timeoutMs);
			v.addEventListener('loadeddata', () => finish(true), { once: true });
			v.addEventListener('error', () => finish(false), { once: true });
			v.src = url;
			v.load();
			v.play().catch(() => {});   // 低電力モードなどで自動再生が止められても、読み込みは進める
		});
	}

	_image(url) {
		return new Promise((resolve, reject) => {
			const im = new Image();
			im.crossOrigin = 'anonymous';
			im.onload = () => resolve(im);
			im.onerror = () => reject(new Error('画像を読めません: ' + url));
			im.src = url;
		});
	}

	_upload() {
		const gl = this.gl;
		gl.bindTexture(gl.TEXTURE_2D, this.tex);
		gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);   // TD と同じく v = 0 を画像の下端にする
		gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, this.source);
	}

	// 目線モード：視点から顔（target）への向きに最も近いカメラの番号
	gazeView() {
		const t = this.views.target, c = this.cam;
		const a = Math.atan2(c[0] - t[0], t[2] - c[2]);
		let best = 0, bd = Infinity;
		this.viewAngles.forEach((b, i) => { const d = Math.abs(b - a); if (d < bd) { bd = d; best = i; } });
		return best;
	}

	// 出力の縦横比（窓の縦横比）
	get aspect() { const s = this.m.window.size; return s[0] / s[1]; }

	render() {
		if (!this.ready) return;
		const gl = this.gl, m = this.m, at = m.layers.atlas, mob = m.mobile.atlas;
		let refPos = m.refCamera.position, refR = [1, 0, 0, 0, 1, 0, 0, 0, 1];
		if (this.views) {
			if (this.isVideo) {
				// 動画の該当フレームへ飛ぶ（全フレームがキーフレームなので速い）。飛び終わるまでは前のフレームを描く
				const i = this.gazeView();
				if (!this.seeking && i !== this.shown) {
					this.seeking = true; this.pending = i;
					this.video.currentTime = (i + 0.5) / m.frames.fps;
				}
				if (this.dirty && this.shown >= 0 && this.video.readyState >= 2) { this._upload(); this.dirty = false; }
			} else if (this.dirty) { this._upload(); this.dirty = false; }
			if (this.shown < 0) return;   // 最初のフレームがまだ届いていない
			const cam = this.views.cameras[this.shown];
			refPos = cam.position; refR = cam.rotation.flat();
		} else if (this.isVideo && this.video.readyState >= 2) this._upload();
		gl.viewport(0, 0, this.canvas.width, this.canvas.height);
		gl.useProgram(this.prog);
		gl.activeTexture(gl.TEXTURE0);
		gl.bindTexture(gl.TEXTURE_2D, this.tex);
		gl.uniform1i(this.u.uTex, 0);
		const rc = m.refCamera, w = m.window;
		gl.uniform3fv(this.u.uCam, this.cam);
		gl.uniform4f(this.u.uWin, w.center[0], w.center[1], w.size[0], w.size[1]);
		gl.uniform4f(this.u.uRef, ...refPos, Math.tan(rc.fovY * Math.PI / 360));
		gl.uniformMatrix3fv(this.u.uRefR, true, refR);
		gl.uniform4f(this.u.uAtlas, at.cols, at.rows, m.layers.count, at.tileWidth / at.tileHeight);
		gl.uniform4f(this.u.uMarch, this.steps, m.depth.near, m.depth.far, this.thickness);
		const bins = new Float32Array(16);
		m.layers.bins.forEach((b, i) => { bins[2 * i] = b[0]; bins[2 * i + 1] = b[1]; });
		gl.uniform2fv(this.u.uBins, bins);
		gl.uniform2f(this.u.uTexel, 1 / mob.width, 1 / mob.height);
		gl.uniform3f(this.u.uBg, 0, 0, 0);
		gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
	}
}
