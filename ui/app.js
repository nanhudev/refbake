import {
  createElement,
  Github,
  CircleHelp,
  Download,
  SlidersHorizontal,
  ImagePlus,
  Box,
  Plus,
  X,
  Layers,
  Boxes,
  ArrowRight,
  ArrowUpRight,
  FileDown,
  Info,
  ScanLine,
  Terminal,
  SplitSquareHorizontal,
  Scan,
  Image as Photo,
  ChevronDown,
  ChevronsLeftRight,
  Play,
  Rotate3d,
  Eclipse,
  Triangle,
  Mouse,
  Maximize,
  Pause,
  Minimize,
} from 'lucide'
import { Viewport } from './viewport.js'
import messages from './copy.json'
import samples from '../refbake/studio/samples/index.json'

const icons = {
  Github,
  CircleHelp,
  Download,
  SlidersHorizontal,
  ImagePlus,
  Box,
  Plus,
  X,
  Layers,
  Boxes,
  ArrowRight,
  ArrowUpRight,
  FileDown,
  Info,
  ScanLine,
  Terminal,
  SplitSquareHorizontal,
  Scan,
  Image: Photo,
  ChevronDown,
  ChevronsLeftRight,
  Play,
  Rotate3d,
  Eclipse,
  Triangle,
  Mouse,
  Maximize,
  Pause,
  Minimize,
}
const $ = (id) => document.getElementById(id)
const all = (selector) => [...document.querySelectorAll(selector)]
const on = (id, fn) => $(id).addEventListener('click', fn)
const wait = (ms) => new Promise((ok) => setTimeout(ok, ms))
const fmt = (number) => (number * 100).toFixed(1) + '%'
const names = Object.keys(samples)
let language = navigator.language.startsWith('zh') ? 'zh' : 'en'
try {
  language =
    ['zh', 'en'].find((l) => localStorage.getItem('refbake-lang') === l) ||
    language
} catch {}
const t = (key) => messages[language][key] || messages.en[key] || key
const file = (id) => $(id).files?.[0]
const ui = {
  local: false,
  provider: false,
  current: null,
  last: null,
  mode: 'compare',
  material: 'texture',
  busy: false,
  loading: false,
  turn: false,
  stage: '',
  ratio: 0.455,
  revision: 0,
  error: '',
  failure: '',
  modeSeq: 0,
}
let viewer
function icon(name) {
  const el = createElement(icons[name])
  el.setAttribute('aria-hidden', 'true')
  return el
}
function tip(el, key) {
  el.title = t(key)
  el.setAttribute('aria-label', el.title)
}
function decorate() {
  for (const el of all('[data-i]')) el.replaceChildren(icon(el.dataset.i))
  for (const [key, item] of Object.entries(samples)) {
    const button = document.createElement('button')
    const image = document.createElement('img')
    image.alt = ''
    image.src = 'samples/' + key + '/thumb.webp'
    button.dataset.sample = key
    button.append(image)
    button.onclick = () =>
      openItem({ key, meta: item, url: 'samples/' + key + '/' })
    $('samples').append(button)
  }
}
function localize() {
  document.documentElement.lang = language === 'zh' ? 'zh-CN' : 'en'
  document.title = t('brand') + ' · ' + t('title')
  for (const el of all('[data-t]')) el.textContent = t(el.dataset.t)
  for (const el of all('[data-tip]')) tip(el, el.dataset.tip)
  for (const el of all('[data-sample]')) {
    el.title = t('sampleNames')[el.dataset.sample]
    el.setAttribute('aria-label', el.title)
  }
  $('status').textContent = t(ui.local ? 'localReady' : 'samplePage')
  $('status').classList.toggle('local', ui.local)
  $('localArea').hidden = !ui.local
  $('publicArea').hidden = ui.local
  $('setup').hidden = ui.local && ui.provider
  updateView()
  updateForm()
}
function updateForm() {
  const photo = file('photo'),
    mesh = file('model')
  $('filename').textContent = photo?.name || t('dropTitle')
  for (const [id, pick, remove, defaultText] of [
    ['model', 'pickMesh', 'removeMesh', ui.provider ? 'meshCTA' : 'chooseMesh'],
    ['alpha', 'pickAlpha', 'removeAlpha', 'chooseMask'],
  ]) {
    const item = file(id)
    $(pick).querySelector('span').textContent = item?.name || t(defaultText)
    $(pick).lastElementChild.hidden = !!item
    $(remove).hidden = !item
  }
  $('build').disabled = ui.busy || !photo || (!ui.provider && !mesh)
  $('build').querySelector('span').textContent = t(
    ui.busy ? 'processing' : mesh ? 'process' : 'generate',
  )
  $('progress').hidden = !ui.busy
  $('progress').querySelector('span').textContent = t(ui.stage)
  $('formNote').textContent = t(
    !ui.provider && !mesh ? 'errorAdapter' : 'neverUpload',
  )
  $('jobError').hidden = !ui.error
  $('jobError').textContent = t(ui.error)
}
function updateView() {
  const { current, mode, material } = ui
  const compare = ['compare', 'naive'].includes(mode)
  const photo = mode === 'photo'
  $('handle').hidden = $('badges').hidden =
    !compare || ui.loading || !!ui.failure
  $('spinner').hidden = !ui.loading
  $('nav').hidden = photo || ui.loading || !!ui.failure
  $('photograph').hidden = !photo
  $('fallback').hidden = photo || !ui.failure
  $('stillLeft').hidden = !compare
  $('viewport').hidden = photo || !!ui.failure
  $('versus').value = mode === 'naive' ? 'naive' : 'compare'
  $('leftLabel').textContent = t(mode === 'naive' ? 'naive' : 'base')
  for (const b of all('[data-mode]')) {
    b.setAttribute(
      'aria-pressed',
      b.dataset.mode === (compare ? 'compare' : mode),
    )
    b.disabled =
      ui.loading ||
      (!!ui.failure && ['coverage', 'compare'].includes(b.dataset.mode))
  }
  for (const b of all('[data-material]')) {
    b.setAttribute('aria-pressed', b.dataset.material === material)
    b.disabled = mode === 'coverage'
  }
  const spinning = !!viewer?.control?.autoRotate
  const expanded = document.body.classList.contains('expanded')
  $('spin').replaceChildren(icon(spinning ? 'Pause' : 'Play'))
  $('spin').setAttribute('aria-pressed', spinning)
  tip($('spin'), spinning ? 'stop' : 'spin')
  $('back').setAttribute('aria-pressed', ui.turn)
  tip($('back'), ui.turn ? 'front' : 'viewBack')
  $('expand').replaceChildren(icon(expanded ? 'Minimize' : 'Maximize'))
  tip($('expand'), expanded ? 'close' : 'openFull')
  const help = {
    naive: 'naiveHint',
    coverage: 'coverageHint',
    photo: 'inputHint',
    refined: 'orbitTip',
  }
  $('hint').textContent = t(
    ui.failure || help[mode] || (innerWidth < 570 ? 'handle' : 'controlTip'),
  )
  if (!current) return
  const { key, meta, report, label } = current
  $('object').textContent = key ? t('sampleNames')[key] : label
  $('counter').textContent = key
    ? String(names.indexOf(key) + 1).padStart(2, '0') +
      ' / ' +
      String(names.length).padStart(2, '0')
    : 'GLB'
  for (const b of all('[data-sample]'))
    b.setAttribute('aria-current', b.dataset.sample === key)
  $('last').hidden = !ui.last || ui.last === current
  $('origin').hidden = !meta
  if (meta) {
    $('origin').href = meta.page_url
    $('origin').title =
      meta.institution + ' · ' + meta.title + ' · ' + meta.license
  }
  for (const [id, name] of [
    ['report', 'report.json'],
    ['download', 'refined.glb'],
    ['input', 'input.glb'],
  ]) {
    $(id).setAttribute('aria-disabled', !report)
    $(id).removeAttribute('href')
    if (report) {
      $(id).href = current.url + name
      $(id).download = (key || 'refbake') + '-' + name
    }
  }
  $('triangles').textContent = report
    ? report.triangles.toLocaleString('en-US')
    : '—'
  $('texture').textContent = report
    ? report.bake.atlas + ' × ' + report.bake.atlas
    : '—'
  $('warning').hidden = !report?.fit.low_match
  if (report) {
    const { input, refined } = report.reference_view
    const value = document.createElement('b')
    value.textContent = fmt(refined.source_iou)
    $('iou').replaceChildren(fmt(input.source_iou), icon('ArrowRight'), value)
  } else $('iou').textContent = '—'
}
function ratio(value) {
  ui.ratio = Math.max(0, Math.min(1, value))
  if (viewer) {
    viewer.ratio = ui.ratio
    viewer.invalidate()
  }
  $('stage').style.setProperty('--pos', ui.ratio * 100 + '%')
  $('handle').setAttribute('aria-valuenow', Math.round(ui.ratio * 100))
}
async function openItem(item) {
  const revision = ++ui.revision
  ui.modeSeq++
  ui.current = item
  ui.loading = true
  ui.failure = ''
  ui.mode = 'compare'
  ui.material = 'texture'
  ui.turn = false
  viewer?.clear()
  ratio(0.455)
  updateView()
  $('photograph').src = item.url + 'reference.png'
  try {
    const res = await fetch(item.url + 'report.json')
    if (!res.ok) throw Error('errorFailed')
    item.report = await res.json()
    if (revision !== ui.revision) return
    if (!viewer) throw Error('noWebGL')
    await viewer.open(item.url, item.report)
  } catch (err) {
    if (revision !== ui.revision) return
    ui.failure = viewer ? 'errorFailed' : 'noWebGL'
    ui.mode = 'refined'
    $('stillLeft').src = item.url + 'input.jpg'
    $('stillRight').src = item.url + 'refined.jpg'
    console.error(err)
  } finally {
    if (revision === ui.revision) {
      ui.loading = false
      updateView()
    }
  }
}
async function changeMode(mode) {
  const step = ++ui.modeSeq
  if (['naive', 'coverage'].includes(mode)) {
    ui.loading = true
    updateView()
    try {
      await viewer.load(mode)
    } catch (err) {
      if (step === ui.modeSeq) {
        ui.loading = false
        updateView()
        $('hint').textContent = t('errorFailed')
      }
      return
    }
    if (step !== ui.modeSeq) return
    ui.loading = false
  }
  if (mode === 'photo') viewer?.spin(false)
  ui.mode = mode
  if (viewer) {
    viewer.mode = mode
    viewer.applySurface()
  }
  updateView()
  viewer?.resize()
}
function listenViewer() {
  const move = (e) => {
    const b = $('stage').getBoundingClientRect()
    ratio((e.clientX - b.left) / b.width)
  }
  const handle = $('handle')
  handle.onpointerdown = (e) => {
    handle.setPointerCapture(e.pointerId)
    move(e)
    e.preventDefault()
  }
  handle.onpointermove = (e) => {
    if (handle.hasPointerCapture(e.pointerId)) move(e)
  }
  handle.onkeydown = (e) => {
    const k = {
      ArrowLeft: ui.ratio - 0.02,
      ArrowRight: ui.ratio + 0.02,
      Home: 0,
      End: 1,
    }[e.key]
    if (k !== undefined) {
      ratio(k)
      e.preventDefault()
    }
  }
  handle.ondblclick = () => ratio(0.5)
  for (const btn of all('[data-mode]'))
    btn.onclick = () => changeMode(btn.dataset.mode)
  for (const btn of all('[data-material]'))
    btn.onclick = () => {
      viewer.surface = ui.material = btn.dataset.material
      viewer.applySurface()
      updateView()
    }
  $('versus').onchange = (e) => changeMode(e.target.value)
  on('home', () => {
    viewer.view(0)
    ui.turn = false
    ratio(0.455)
    updateView()
  })
  on('back', () => {
    ui.turn = !ui.turn
    viewer.view(ui.turn ? 180 : 0)
    updateView()
  })
  on('spin', () => {
    ui.turn = false
    viewer.spin(!viewer.control.autoRotate)
    updateView()
  })
  on('expand', () => {
    document.body.classList.toggle('expanded')
    updateView()
  })
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !$('guide').open) {
      document.body.classList.remove('expanded')
      updateView()
    }
  })
  on('language', () => {
    language = language === 'zh' ? 'en' : 'zh'
    try {
      localStorage.setItem('refbake-lang', language)
    } catch {}
    localize()
  })
  on('help', () => $('guide').showModal())
  on('localRun', () => $('guide').showModal())
  on('close', () => $('guide').close())
  $('guide').onclick = (e) => {
    if (e.target === $('guide') && !e.target.matches(':hover'))
      $('guide').close()
  }
  on('last', () => {
    if (ui.last) openItem(ui.last)
  })
  window.addEventListener('resize', () => updateView())
}
const errors = {
  image_limit: 'errorSize',
  invalid_image: 'errorImage',
  size: 'errorSize',
  empty_matte: 'errorEmpty',
  invalid_glb: 'errorMesh',
  mesh_limit: 'errorMesh',
  external_resources: 'errorMesh',
  flat_input: 'errorMesh',
  static_mesh_only: 'errorMesh',
  busy: 'errorBusy',
  missing_adapter: 'errorAdapter',
}
let thumbnail = ''
function changed(id) {
  const item = file(id)
  ui.error = ''
  if (
    item &&
    item.size > { photo: 28000000, model: 64000000, alpha: 9000000 }[id]
  ) {
    ui.error = 'errorSize'
    $(id).value = ''
  }
  if (id === 'photo') {
    if (thumbnail) URL.revokeObjectURL(thumbnail)
    $('tiny').hidden = true
    if (file('photo')) {
      thumbnail = URL.createObjectURL(file('photo'))
      $('tiny').onload = () => {
        $('tiny').hidden = false
      }
      $('tiny').onerror = () => {
        $('tiny').hidden = true
      }
      $('tiny').src = thumbnail
    }
  }
  updateForm()
}
function listenLocal() {
  for (const [id, pick, remove] of [
    ['model', 'pickMesh', 'removeMesh'],
    ['alpha', 'pickAlpha', 'removeAlpha'],
    ['photo', 'drop'],
  ]) {
    on(pick, () => $(id).click())
    if (remove)
      on(remove, () => {
        $(id).value = ''
        changed(id)
      })
    $(id).onchange = () => changed(id)
  }
  on('settings', () => {
    $('options').hidden = !$('options').hidden
    $('settings').setAttribute('aria-expanded', !$('options').hidden)
  })
  document.addEventListener('dragover', (e) => {
    if (!e.dataTransfer.types.includes('Files')) return
    e.preventDefault()
    if (!ui.busy) $('drop').classList.add('over')
  })
  document.addEventListener('dragleave', (e) => {
    if (!e.relatedTarget) $('drop').classList.remove('over')
  })
  document.addEventListener('drop', (e) => {
    e.preventDefault()
    $('drop').classList.remove('over')
    if (ui.busy) return
    for (const entry of e.dataTransfer.files) {
      const transfer = new DataTransfer()
      const id = /\.glb$/i.test(entry.name) ? 'model' : 'photo'
      transfer.items.add(entry)
      $(id).files = transfer.files
      changed(id)
    }
  })
  $('job').onsubmit = async (e) => {
    e.preventDefault()
    if (ui.busy || !file('photo')) return
    const form = new FormData(e.target)
    for (const key of ['model', 'alpha']) if (!file(key)) form.delete(key)
    const label = file('photo').name
    ui.busy = true
    ui.error = ''
    ui.stage = 'reading'
    e.target.querySelector('fieldset').disabled = true
    updateForm()
    try {
      const json = async (url, options) => {
        const response = await fetch(url, options)
        const obj = await response.json()
        if (!response.ok || obj.error) throw Error(obj.error || 'failed')
        return obj
      }
      const { id } = await json('/api/jobs', {
        method: 'POST',
        headers: { 'X-RefBake': '1' },
        body: form,
      })
      const path = '/api/jobs/' + id
      while (true) {
        await wait(360)
        const status = await json(path)
        ui.stage = status.stage
        updateForm()
        if (status.stage === 'finished') break
      }
      ui.last = { label, url: path + '/' }
      await openItem(ui.last)
      if (innerWidth <= 830) window.scrollTo({ top: 0, behavior: 'smooth' })
    } catch (err) {
      ui.error = errors[err.message] || 'errorFailed'
    } finally {
      ui.busy = false
      e.target.querySelector('fieldset').disabled = false
      updateForm()
    }
  }
}
async function boot() {
  decorate()
  try {
    viewer = new Viewport($('viewport'), () => {
      ui.turn = false
      updateView()
    })
  } catch {}
  listenViewer()
  localize()
  const key = names.includes(location.hash.slice(1))
    ? location.hash.slice(1)
    : names[0]
  openItem({ key, meta: samples[key], url: 'samples/' + key + '/' })
  if (['127.0.0.1', 'localhost'].includes(location.hostname)) {
    try {
      const api = await fetch('/api/config')
      if (api.ok) {
        const config = await api.json()
        if (config.name === 'RefBake') {
          ui.local = true
          ui.provider = config.provider
          listenLocal()
          localize()
        }
      }
    } catch {}
  }
}
boot()
