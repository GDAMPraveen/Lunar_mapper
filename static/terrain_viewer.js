import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const SCENE_SIZE = 10.0;
const BASE_DEPTH = 0.42;

const HYPSO_STOPS = [
    [0.00, [30, 58, 95]],
    [0.25, [45, 106, 106]],
    [0.50, [140, 143, 88]],
    [0.75, [200, 155, 98]],
    [1.00, [241, 236, 228]],
];

function sampleHypso(t) {
    const x = Math.max(0, Math.min(1, t));
    for (let i = 0; i < HYPSO_STOPS.length - 1; i++) {
        const [t0, c0] = HYPSO_STOPS[i];
        const [t1, c1] = HYPSO_STOPS[i + 1];
        if (x <= t1) {
            const u = (x - t0) / Math.max(t1 - t0, 1e-6);
            return [
                c0[0] + u * (c1[0] - c0[0]),
                c0[1] + u * (c1[1] - c0[1]),
                c0[2] + u * (c1[2] - c0[2]),
            ];
        }
    }
    return HYPSO_STOPS[HYPSO_STOPS.length - 1][1];
}

function loadImage(url) {
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.crossOrigin = "anonymous";
        img.onload = () => resolve(img);
        img.onerror = () => reject(new Error(`Failed to load texture: ${url}`));
        img.src = url;
    });
}

function createSkirtGeometry(topCoords, baseZ) {
    const n = topCoords.length;
    const positions = new Float32Array((n - 1) * 6 * 3);
    let ptr = 0;
    for (let i = 0; i < n - 1; i++) {
        const [x0, y0, z0] = topCoords[i];
        const [x1, y1, z1] = topCoords[i + 1];
        // Two triangles per vertical quad
        positions.set([x0, y0, z0, x0, y0, baseZ, x1, y1, z1], ptr); ptr += 9;
        positions.set([x1, y1, z1, x0, y0, baseZ, x1, y1, baseZ], ptr); ptr += 9;
    }
    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geom.computeVertexNormals();
    return geom;
}

class TerrainViewer {
    constructor() {
        this.container = null;
        this.renderer = null;
        this.scene = null;
        this.camera = null;
        this.controls = null;
        this.group = null;
        this.topMesh = null;
        this.skirtMeshes = [];
        this.bottomMesh = null;
        this.textures = { image: null, hillshade: null, elevation: null, hazard: null };
        this.rawImg = null;
        this.markerGroup = null;
        this.zones = [];
        this.data = null;
        this.exaggeration = 5.0;
        this.textureMode = "image";
        this.raycaster = new THREE.Raycaster();
        this.pointer = new THREE.Vector2();
        this.onHover = null;
        this.rafId = null;
        this.resizeObserver = null;
    }

    init(container, { onHover } = {}) {
        if (this.renderer) return;
        this.container = container;
        this.onHover = onHover || null;

        this.scene = new THREE.Scene();
        this.scene.background = new THREE.Color(0x020617);

        const w = Math.max(container.clientWidth, 1);
        const h = Math.max(container.clientHeight, 1);
        this.camera = new THREE.PerspectiveCamera(40, w / h, 0.05, 250);
        this.camera.position.set(8.5, 6.2, 9.8);

        this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
        this.renderer.setSize(w, h);
        this.renderer.outputColorSpace = THREE.SRGBColorSpace;
        container.appendChild(this.renderer.domElement);

        this.controls = new OrbitControls(this.camera, this.renderer.domElement);
        this.controls.enableDamping = true;
        this.controls.dampingFactor = 0.07;
        this.controls.minDistance = 1.2;
        this.controls.maxDistance = 45.0;
        this.controls.maxPolarAngle = Math.PI * 0.495;

        this.renderer.domElement.addEventListener("pointermove", (e) => this._handlePointerMove(e));
        this.renderer.domElement.addEventListener("pointerleave", () => {
            if (this.onHover) this.onHover(null);
        });

        this.resizeObserver = new ResizeObserver(() => this.resize());
        this.resizeObserver.observe(container);

        const animate = () => {
            this.rafId = requestAnimationFrame(animate);
            this.controls.update();
            this.renderer.render(this.scene, this.camera);
        };
        animate();
    }

    resize() {
        if (!this.renderer || !this.container) return;
        const w = this.container.clientWidth;
        const h = this.container.clientHeight;
        if (w <= 0 || h <= 0) return;
        this.camera.aspect = w / h;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(w, h);
    }

    _clearMesh() {
        if (this.group) {
            this.scene.remove(this.group);
            if (this.topMesh) {
                this.topMesh.geometry.dispose();
                this.topMesh.material.dispose();
            }
            for (const m of this.skirtMeshes) {
                m.geometry.dispose();
                m.material.dispose();
            }
            if (this.bottomMesh) {
                this.bottomMesh.geometry.dispose();
                this.bottomMesh.material.dispose();
            }
            this.group = null;
            this.topMesh = null;
            this.skirtMeshes = [];
            this.bottomMesh = null;
            this.markerGroup = null;
        }
        this.zones = [];
        for (const k of Object.keys(this.textures)) {
            if (this.textures[k]) {
                this.textures[k].dispose();
                this.textures[k] = null;
            }
        }
    }

    _buildHypsoTexture(heights, mw, mh, zMin, zMax, hsImg) {
        const hsCanvas = document.createElement("canvas");
        hsCanvas.width = mw;
        hsCanvas.height = mh;
        const hsCtx = hsCanvas.getContext("2d");
        hsCtx.drawImage(hsImg, 0, 0, mw, mh);
        const hsData = hsCtx.getImageData(0, 0, mw, mh).data;

        const outCanvas = document.createElement("canvas");
        outCanvas.width = mw;
        outCanvas.height = mh;
        const outCtx = outCanvas.getContext("2d");
        const outImg = outCtx.createImageData(mw, mh);
        const dst = outImg.data;
        const span = Math.max(zMax - zMin, 1e-5);

        for (let i = 0; i < mw * mh; i++) {
            const t = (heights[i] - zMin) / span;
            const [r, g, b] = sampleHypso(t);
            const shade = 0.48 + 0.62 * (hsData[i * 4] / 255.0);
            const p = i * 4;
            dst[p] = Math.min(255, Math.round(r * shade));
            dst[p + 1] = Math.min(255, Math.round(g * shade));
            dst[p + 2] = Math.min(255, Math.round(b * shade));
            dst[p + 3] = 255;
        }
        outCtx.putImageData(outImg, 0, 0);
        const tex = new THREE.CanvasTexture(outCanvas);
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.needsUpdate = true;
        return tex;
    }

    async loadTerrain(payload, { textureMode = "image", keepCamera = false } = {}) {
        const res = await fetch(payload.height_url);
        if (!res.ok) throw new Error("Failed to download float32 heightfield.");
        const buf = await res.arrayBuffer();
        const heights = new Float32Array(buf);
        const mw = payload.width;
        const mh = payload.height;
        if (heights.length !== mw * mh) {
            throw new Error(`Heightfield size mismatch (${heights.length} != ${mw * mh}).`);
        }

        const [rawImg, hsImg] = await Promise.all([
            loadImage(payload.texture_url),
            loadImage(payload.hillshade_url),
        ]);

        let zMin = Infinity, zMax = -Infinity;
        for (let i = 0; i < heights.length; i++) {
            const v = heights[i];
            if (Number.isFinite(v)) {
                if (v < zMin) zMin = v;
                if (v > zMax) zMax = v;
            }
        }
        if (!Number.isFinite(zMin)) { zMin = 0; zMax = 1; }
        const relief = Math.max(zMax - zMin, 1e-4);

        const physW = Math.max(payload.physical_width_m, 1e-3);
        const physH = Math.max(payload.physical_height_m, 1e-3);
        const maxSpan = Math.max(physW, physH);
        const scaleXY = SCENE_SIZE / maxSpan;
        const wScene = physW * scaleXY;
        const hScene = physH * scaleXY;

        // Auto-select exaggeration targeting ~14% vertical-to-horizontal relief ratio
        const rawRatio = relief / maxSpan;
        const autoExag = rawRatio > 1e-6
            ? Math.max(1, Math.min(30, Math.round((0.14 / rawRatio) * 2) / 2))
            : 5;

        this._clearMesh();

        const imgTex = new THREE.Texture(rawImg);
        imgTex.colorSpace = THREE.SRGBColorSpace;
        imgTex.anisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());
        imgTex.needsUpdate = true;

        const hsTex = new THREE.Texture(hsImg);
        hsTex.colorSpace = THREE.SRGBColorSpace;
        hsTex.needsUpdate = true;

        const elevTex = this._buildHypsoTexture(heights, mw, mh, zMin, zMax, hsImg);
        this.rawImg = rawImg;
        this.textures = { image: imgTex, hillshade: hsTex, elevation: elevTex, hazard: null };
        this.textureMode = this.textures[textureMode] ? textureMode : "image";

        this.data = {
            heights, mw, mh, zMin, zMax, relief,
            scaleXY, wScene, hScene,
            isMetric: Boolean(payload.stats?.is_calibrated_metric),
            pixelSizeM: payload.stats?.pixel_size_m || 1,
        };
        this.exaggeration = autoExag;

        this.group = new THREE.Group();
        this.group.rotation.x = -Math.PI / 2; // local +Y (North) -> world -Z, local +Z (Up) -> world +Y

        const geom = new THREE.PlaneGeometry(wScene, hScene, mw - 1, mh - 1);
        const mat = new THREE.MeshBasicMaterial({ map: this.textures[this.textureMode] });
        this.topMesh = new THREE.Mesh(geom, mat);
        this.group.add(this.topMesh);

        const bottomGeom = new THREE.PlaneGeometry(wScene, hScene);
        const bottomMat = new THREE.MeshBasicMaterial({ color: 0x090d16, side: THREE.DoubleSide });
        this.bottomMesh = new THREE.Mesh(bottomGeom, bottomMat);
        this.bottomMesh.position.z = -BASE_DEPTH;
        this.group.add(this.bottomMesh);

        this.scene.add(this.group);
        this.markerGroup = new THREE.Group();
        this.group.add(this.markerGroup);
        this._applyHeights();

        if (!keepCamera) this.resetCamera();
        this.resize();
        return { autoExag, zMin, zMax };
    }

    _applyHeights() {
        if (!this.data || !this.topMesh) return;
        const { heights, mw, mh, zMin, scaleXY } = this.data;
        const pos = this.topMesh.geometry.attributes.position;
        const zScale = scaleXY * this.exaggeration;

        for (let i = 0; i < heights.length; i++) {
            const v = Number.isFinite(heights[i]) ? heights[i] : zMin;
            pos.setZ(i, (v - zMin) * zScale);
        }
        pos.needsUpdate = true;

        // Rebuild the 4 solid crustal skirts
        for (const m of this.skirtMeshes) {
            this.group.remove(m);
            m.geometry.dispose();
            m.material.dispose();
        }
        this.skirtMeshes = [];

        const getPt = (r, c) => {
            const idx = r * mw + c;
            return [pos.getX(idx), pos.getY(idx), pos.getZ(idx)];
        };
        const edges = [
            { pts: Array.from({ length: mw }, (_, c) => getPt(0, c)), color: 0x0f172a },          // North
            { pts: Array.from({ length: mw }, (_, c) => getPt(mh - 1, c)), color: 0x162033 },     // South
            { pts: Array.from({ length: mh }, (_, r) => getPt(r, 0)), color: 0x1e293b },          // West
            { pts: Array.from({ length: mh }, (_, r) => getPt(r, mw - 1)), color: 0x111827 },     // East
        ];
        for (const edge of edges) {
            const g = createSkirtGeometry(edge.pts, -BASE_DEPTH);
            const m = new THREE.MeshBasicMaterial({ color: edge.color, side: THREE.DoubleSide });
            const mesh = new THREE.Mesh(g, m);
            this.group.add(mesh);
            this.skirtMeshes.push(mesh);
        }
        this._rebuildMarkers();
    }

    setExaggeration(val) {
        this.exaggeration = Math.max(0.5, Number(val) || 1);
        this._applyHeights();
    }

    setTextureMode(mode) {
        if (!this.textures[mode]) return;
        this.textureMode = mode;
        if (this.topMesh) {
            this.topMesh.material.map = this.textures[mode];
            this.topMesh.material.needsUpdate = true;
        }
    }


    _makeBadgeTexture(rank) {
        const c = document.createElement("canvas");
        c.width = 64;
        c.height = 64;
        const ctx = c.getContext("2d");
        ctx.beginPath();
        ctx.arc(32, 32, 24, 0, Math.PI * 2);
        ctx.fillStyle = "#0f172a";
        ctx.fill();
        ctx.lineWidth = 6;
        ctx.strokeStyle = "#22d3ee";
        ctx.stroke();
        ctx.fillStyle = "#ffffff";
        ctx.font = "bold 28px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(rank), 32, 33);
        const tex = new THREE.CanvasTexture(c);
        tex.colorSpace = THREE.SRGBColorSpace;
        return tex;
    }

    _rebuildMarkers() {
        if (!this.markerGroup || !this.data) return;
        while (this.markerGroup.children.length) {
            const ch = this.markerGroup.children.pop();
            if (ch.geometry) ch.geometry.dispose();
            if (ch.material) {
                if (ch.material.map) ch.material.map.dispose();
                ch.material.dispose();
            }
        }
        if (!this.zones.length) return;
        const { heights, mw, mh, zMin, scaleXY, wScene, hScene } = this.data;
        const zScale = scaleXY * this.exaggeration;
        const stemH = 0.55;

        for (const zitem of this.zones) {
            const col = Math.max(0, Math.min(mw - 1, Math.round(zitem.u * (mw - 1))));
            const row = Math.max(0, Math.min(mh - 1, Math.round(zitem.v * (mh - 1))));
            const x = (col / Math.max(mw - 1, 1) - 0.5) * wScene;
            const y = (0.5 - row / Math.max(mh - 1, 1)) * hScene;
            const zVal = Number.isFinite(heights[row * mw + col]) ? heights[row * mw + col] : zMin;
            const z = (zVal - zMin) * zScale;

            const lineGeom = new THREE.BufferGeometry().setFromPoints([
                new THREE.Vector3(x, y, z + 0.02),
                new THREE.Vector3(x, y, z + stemH),
            ]);
            const lineMat = new THREE.LineBasicMaterial({ color: 0x22d3ee });
            this.markerGroup.add(new THREE.Line(lineGeom, lineMat));

            const spMat = new THREE.SpriteMaterial({
                map: this._makeBadgeTexture(zitem.rank),
                depthTest: false,
            });
            const sp = new THREE.Sprite(spMat);
            sp.position.set(x, y, z + stemH + 0.22);
            sp.scale.set(0.55, 0.55, 1);
            sp.renderOrder = 10;
            this.markerGroup.add(sp);
        }
    }

    async setHazardOverlay(hazardUrl, zones = [], showMarkers = true) {
        if (!this.data || !this.rawImg) return;
        const hazImg = await loadImage(hazardUrl);
        const w = this.rawImg.width;
        const h = this.rawImg.height;
        const c = document.createElement("canvas");
        c.width = w;
        c.height = h;
        const ctx = c.getContext("2d");
        ctx.drawImage(this.rawImg, 0, 0, w, h);
        ctx.globalAlpha = 0.68;
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(hazImg, 0, 0, w, h);
        ctx.globalAlpha = 1.0;

        if (this.textures.hazard) this.textures.hazard.dispose();
        const tex = new THREE.CanvasTexture(c);
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.needsUpdate = true;
        this.textures.hazard = tex;

        this.zones = showMarkers ? (zones || []) : [];
        this._rebuildMarkers();
        if (this.textureMode === "hazard" && this.topMesh) {
            this.topMesh.material.map = tex;
            this.topMesh.material.needsUpdate = true;
        }
    }

    clearHazardOverlay() {
        if (this.textures.hazard) {
            this.textures.hazard.dispose();
            this.textures.hazard = null;
        }
        this.zones = [];
        this._rebuildMarkers();
        if (this.textureMode === "hazard") this.setTextureMode("image");
    }

    focusZone(u, v) {
        if (!this.data || !this.controls || !this.camera) return;
        const { heights, mw, mh, zMin, scaleXY, wScene, hScene } = this.data;
        const col = Math.max(0, Math.min(mw - 1, Math.round(u * (mw - 1))));
        const row = Math.max(0, Math.min(mh - 1, Math.round(v * (mh - 1))));
        const x = (col / Math.max(mw - 1, 1) - 0.5) * wScene;
        const yLocal = (0.5 - row / Math.max(mh - 1, 1)) * hScene;
        const zVal = Number.isFinite(heights[row * mw + col]) ? heights[row * mw + col] : zMin;
        const yWorld = (zVal - zMin) * scaleXY * this.exaggeration;
        const zWorld = -yLocal;
        this.controls.target.set(x, yWorld, zWorld);
        this.camera.position.set(x + 2.8, yWorld + 2.6, zWorld + 3.0);
        this.controls.update();
    }

    resetCamera() {
        if (!this.camera || !this.controls) return;
        this.camera.position.set(7.8, 5.2, 8.8);
        this.controls.target.set(0, 0.35, 0);
        this.controls.update();
    }

    _handlePointerMove(e) {
        if (!this.onHover || !this.topMesh || !this.data) return;
        const rect = this.renderer.domElement.getBoundingClientRect();
        this.pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
        this.pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
        this.raycaster.setFromCamera(this.pointer, this.camera);
        const hits = this.raycaster.intersectObject(this.topMesh, false);
        if (!hits.length || !hits[0].uv) {
            this.onHover(null);
            return;
        }
        const { mw, mh, heights, isMetric, pixelSizeM } = this.data;
        const col = Math.max(0, Math.min(mw - 1, Math.round(hits[0].uv.x * (mw - 1))));
        const row = Math.max(0, Math.min(mh - 1, Math.round((1 - hits[0].uv.y) * (mh - 1))));
        this.onHover({
            z: heights[row * mw + col],
            isMetric,
            xM: col * pixelSizeM,
            yM: row * pixelSizeM,
        });
    }
}

window.LunarTerrainViewer = new TerrainViewer();
