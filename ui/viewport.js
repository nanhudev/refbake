import {
  Clock,
  Color,
  DoubleSide,
  Group,
  Matrix4,
  MeshBasicMaterial,
  MeshStandardMaterial,
  PerspectiveCamera,
  OrthographicCamera,
  HemisphereLight,
  DirectionalLight,
  Scene,
  SRGBColorSpace,
  Vector3,
  WebGLRenderer,
} from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'

const radians = Math.PI / 180
const origin = new Vector3()
const loader = new GLTFLoader()

function free(node) {
  node.traverse((obj) => {
    if (!obj.isMesh) return
    obj.geometry.dispose()
    const seen = new Set()
    for (const mat of [
      ...Object.values(obj.userData.shaders || {}),
      obj.material,
    ]) {
      for (const item of Object.values(mat)) {
        if (item?.isTexture && !seen.has(item)) {
          seen.add(item)
          item.image?.close?.()
          item.dispose()
        }
      }
      mat.dispose()
    }
  })
}

function sceneFor(gltf, camera) {
  const scene = new Scene()
  const frame = new Group()
  const rot = camera.rotation
  frame.quaternion.setFromRotationMatrix(
    new Matrix4().set(...rot[0], 0, ...rot[1], 0, ...rot[2], 0, 0, 0, 0, 1),
  )
  frame.scale.setScalar(1 / camera.unit)
  const center = new Group()
  center.position.fromArray(camera.origin).negate()
  gltf.traverse((obj) => {
    if (!obj.isMesh) return
    const src = obj.material
    if (src.map) src.map.anisotropy = 4
    const shaded = new MeshStandardMaterial({
      color: 0xd2d0c9,
      roughness: 0.8,
      metalness: 0,
      side: DoubleSide,
    })
    const textured = new MeshBasicMaterial({
      color: src.color || new Color(0xffffff),
      map: src.map,
      vertexColors: !!obj.geometry.attributes.color,
      side: DoubleSide,
      toneMapped: false,
    })
    const wire = new MeshBasicMaterial({
      color: 0xc6df9e,
      wireframe: true,
      side: DoubleSide,
    })
    obj.userData.shaders = { texture: textured, clay: shaded, wire }
    obj.material = textured
    src.dispose()
  })
  center.add(gltf)
  frame.add(center)
  scene.add(frame)
  const light = new DirectionalLight(0xfff2db, 2.0)
  light.position.set(2, 4, 3)
  scene.add(new HemisphereLight(0xfffaf3, 0x9c9997, 1.55), light)
  return scene
}

export class Viewport {
  constructor(canvas, onChange) {
    this.renderer = new WebGLRenderer({
      canvas,
      alpha: true,
      antialias: true,
      powerPreference: 'low-power',
    })
    this.renderer.setClearColor(0, 0)
    this.renderer.outputColorSpace = SRGBColorSpace
    this.renderer.autoClear = false
    this.canvas = canvas
    this.onChange = onChange
    this.cache = new Map()
    this.ratio = 0.46
    this.mode = 'compare'
    this.surface = 'texture'
    this.clock = new Clock()
    this.request = 0
    this.version = 0
    this.frame = () => {
      this.request = 0
      const dt = Math.min(0.065, this.clock.getDelta())
      this.control?.update(dt)
      this.draw()
      if (this.control?.autoRotate) this.invalidate()
    }
    this.resizeObserver = new ResizeObserver(() => this.resize())
    this.resizeObserver.observe(canvas)
    canvas.addEventListener('webglcontextrestored', () => this.invalidate())
  }
  invalidate() {
    if (!this.request) this.request = requestAnimationFrame(this.frame)
  }
  clear() {
    this.version++
    this.controller?.abort()
    this.controller = new AbortController()
    this.control?.dispose()
    this.control = null
    for (const v of this.cache.values()) free(v)
    this.cache.clear()
    this.invalidate()
  }
  async open(url, report) {
    this.clear()
    this.url = url
    this.fit = report.camera
    // Keep the photographed bounding rectangle prominent on wide screens.
    const shape = report.frame || null
    this.frameAspect = shape ? shape[0] / shape[1] : 1
    this.mode = 'compare'
    this.surface = 'texture'
    const p = this.fit.perspective
    this.distance = p ? 1 / p : 8
    this.camera = p
      ? new PerspectiveCamera(45, 1, 0.01, 100)
      : new OrthographicCamera(-1, 1, 1, -1, 0.01, 100)
    this.camera.position.set(0, 0, this.distance)
    const ctl = (this.control = new OrbitControls(this.camera, this.canvas))
    ctl.enableDamping = true
    ctl.dampingFactor = 0.14
    ctl.rotateSpeed = 0.82
    ctl.zoomSpeed = 0.84
    ctl.minDistance = 0.66
    ctl.maxDistance = this.distance * 5
    ctl.maxZoom = 7
    ctl.minZoom = 0.2
    ctl.autoRotateSpeed = 1.45
    ctl.addEventListener('change', () => {
      this.projection()
      this.invalidate()
    })
    ctl.addEventListener('start', () => {
      this.spin(false)
      this.onChange()
    })
    this.resize()
    await Promise.all(['input', 'refined'].map((k) => this.load(k)))
    this.invalidate()
  }
  async load(name) {
    if (this.cache.has(name)) return
    const version = this.version
    const res = await fetch(this.url + name + '.glb', {
      signal: this.controller.signal,
    })
    if (!res.ok) throw Error('errorMesh')
    const data = await res.arrayBuffer()
    const { scene } = await loader.parseAsync(data, '')
    if (version !== this.version || this.cache.has(name)) {
      free(scene)
      return
    }
    this.cache.set(name, sceneFor(scene, this.fit))
    this.applySurface()
  }
  projection() {
    if (!this.camera || !this.width || !this.height) return
    const { width: w, height: h, fit, camera: c } = this
    const aspect = w / h
    const frame = this.zoom * Math.min(1, aspect)
    const scale = fit.scale * frame
    if (c.isPerspectiveCamera) {
      c.aspect = aspect
      c.fov = (2 * Math.atan(0.5 / (this.distance * scale))) / radians
    } else {
      c.right = (aspect * 0.5) / scale
      c.left = -c.right
      c.top = 0.5 / scale
      c.bottom = -c.top
    }
    c.updateProjectionMatrix()
    const m = c.projectionMatrix.elements
    const ox = ((2 * fit.offset[0] - 1) * frame) / aspect
    const oy = (1 - 2 * fit.offset[1]) * frame
    if (c.isPerspectiveCamera) {
      m[8] = -ox
      m[9] = -oy
    } else {
      m[12] = ox * c.zoom
      m[13] = oy * c.zoom
    }
    c.projectionMatrixInverse.copy(c.projectionMatrix).invert()
  }
  resize() {
    const canvas = this.canvas
    const w = (this.width = canvas.clientWidth)
    const h = (this.height = canvas.clientHeight)
    if (!w || !h) return
    const fill = Math.min(w - 18, (h - 48) * Math.max(this.frameAspect || 1, 1))
    this.zoom = Math.min(1.25, fill / Math.min(w, h))
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1))
    this.renderer.setSize(w, h, false)
    this.projection()
    this.invalidate()
  }
  view(yaw = 0) {
    if (!this.control) return
    this.spin(false)
    this.control.reset()
    this.camera.position.set(
      this.distance * Math.sin(yaw * radians),
      0,
      this.distance * Math.cos(yaw * radians),
    )
    this.control.target.copy(origin)
    this.camera.lookAt(origin)
    this.control.update()
    this.projection()
    this.invalidate()
  }
  spin(value) {
    if (!this.control) return
    this.control.autoRotate = value
    this.invalidate()
  }
  applySurface() {
    for (const [name, scene] of this.cache) {
      scene.traverse((obj) => {
        if (obj.isMesh)
          obj.material =
            obj.userData.shaders[name === 'coverage' ? 'texture' : this.surface]
      })
    }
    this.invalidate()
  }
  draw() {
    const r = this.renderer
    r.setScissorTest(false)
    r.clear()
    if (!this.control || this.mode === 'photo') return
    const { width: w, height: h, mode } = this
    const cut = Math.round(w * this.ratio)
    const draw = (key, x, width) => {
      if (width < 1 || !this.cache.has(key)) return
      r.setScissor(x, 0, width, h)
      r.setScissorTest(true)
      r.render(this.cache.get(key), this.camera)
    }
    if (['compare', 'naive'].includes(mode)) {
      draw(mode === 'naive' ? 'naive' : 'input', 0, cut)
      draw('refined', cut, w - cut)
    } else {
      draw(mode, 0, w)
    }
    r.setScissorTest(false)
  }
}
