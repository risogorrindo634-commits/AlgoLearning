// 学习页面。内容全部来自 docs 下的 Markdown，目录来自 catalog.json（由 scripts/build_catalog.py 生成）。
'use strict'

const REPO = 'https://github.com/risogorrindo634-commits/AlgoLearning'
const VENDOR = 'site/vendor/'
const STORE = 'algolearning'
const YEARS = [['2020 及以前', 0, 2020], ['2021 – 2022', 2021, 2022], ['2023', 2023, 2023], ['2024', 2024, 2024], ['2025', 2025, 2025], ['2026', 2026, 9999]]
const ALERTS = { NOTE: '说明', TIP: '提示', IMPORTANT: '重要', WARNING: '注意', CAUTION: '警告' }

const $ = (selector, root = document) => root.querySelector(selector)
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)]
const esc = value => String(value).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`)
const href = (id, slug) => '#/' + id + (slug ? '?s=' + encodeURIComponent(slug) : '')
const main = $('#main')

let families = [], routes = [], items = [], byId = {}
let visit = 0 // 每次换页加一，用来丢弃过期的异步结果

// —— 学习进度：只存在当前浏览器 ——
const state = { done: [], last: '' }
try { Object.assign(state, JSON.parse(localStorage.getItem(STORE))) } catch { /* 存储不可用时从空进度开始 */ }
const save = () => { try { localStorage.setItem(STORE, JSON.stringify(state)) } catch { /* 同上 */ } }
const isDone = id => state.done.includes(id)
const doneClass = id => isDone(id) ? ' done' : ''
const countDone = list => list.filter(item => isDone(item.id)).length

// —— 载入 ——
const scripts = {}
const loadScript = file => scripts[file] ??= new Promise((resolve, reject) => {
  const node = document.createElement('script')
  node.src = VENDOR + file
  node.onload = resolve
  node.onerror = () => { delete scripts[file]; node.remove(); reject(new Error('无法载入 ' + file)) }
  document.head.append(node)
})
const docs = {}
const loadDoc = id => docs[id] ??= fetch(id + '.md', { cache: 'no-cache' }).then(response => {
  if (response.ok) return response.text()
  throw Object.assign(new Error('HTTP ' + response.status), { status: response.status })
}).catch(error => { delete docs[id]; throw error })

// —— Markdown ——
const slugify = text => text.trim().toLowerCase().replace(/[^\p{L}\p{M}\p{N}\p{Pc}\- ]/gu, '').replace(/ /g, '-')

const tex = (source, displayMode) => {
  const html = katex.renderToString(source, { displayMode, throwOnError: false, output: 'html' })
  return displayMode ? `<div class="math">${html}</div>` : html
}
const inlineMath = {
  name: 'inlineMath', level: 'inline',
  start: text => { const at = text.indexOf('$'); return at < 0 ? undefined : at },
  tokenizer(text) {
    // 与 GitHub 一致：$`…`$，或 $…$（内侧不留空格，右侧不紧跟数字）
    const match = /^\$`([^`\n]+)`\$/.exec(text) || /^\$\$([^$\n]+)\$\$/.exec(text) || /^\$(?![\s$])((?:\\[^\n]|[^\\$\n])+?)(?<!\s)\$(?![\d`])/.exec(text)
    if (match) return { type: 'inlineMath', raw: match[0], text: match[1] }
  },
  renderer: token => tex(token.text, false)
}
const blockMath = {
  name: 'blockMath', level: 'block',
  start: text => text.match(/^\$\$/m)?.index,
  tokenizer(text) {
    const match = /^\$\$\s*\n?([\s\S]+?)\n?\s*\$\$[ \t]*(?:\n|$)/.exec(text)
    if (match) return { type: 'blockMath', raw: match[0], text: match[1] }
  },
  renderer: token => tex(token.text, true)
}

let parser
const loadParser = async () => {
  if (!$('#katex-css')) {
    const link = Object.assign(document.createElement('link'), { id: 'katex-css', rel: 'stylesheet', href: VENDOR + 'katex/katex.min.css' })
    document.head.append(link)
  }
  await Promise.all(['marked.umd.js', 'purify.min.js', 'katex/katex.min.js'].map(loadScript))
  parser ??= new marked.Marked({
    gfm: true,
    extensions: [inlineMath, blockMath],
    renderer: { code({ text, lang }) { return lang === 'math' ? tex(text, true) : false } }
  })
}

// 把文章里的相对地址换成站内路由或可直接访问的地址
const resolveLink = (raw, id) => {
  if (/^[a-z][a-z\d+.-]*:|^\/\//i.test(raw)) return raw
  const [path, hash = ''] = raw.split('#')
  const slug = decodeURIComponent(hash)
  if (!path) return href(id, slug)
  const parts = ('docs/' + id).split('/').slice(0, -1)
  for (const part of decodeURIComponent(path).split('/')) {
    if (part === '..') parts.pop()
    else if (part && part !== '.') parts.push(part)
  }
  const full = parts.join('/')
  if (full === 'README.md') return '#/'
  if (!full.startsWith('docs/')) return `${REPO}/blob/main/${full}`
  return full.endsWith('.md') ? href(full.slice(5, -3), slug) : full.slice(5)
}

// 文件末尾的“上一篇 / 返回目录 / 下一篇”是给 GitHub 用的，页面有自己的翻页
const dropFooter = text => text.replace(/\n(?:---\s*\n+)?[^\n]*\[返回目录\]\([^\n]*\s*$/, '\n')

const renderDoc = (source, id) => {
  const box = document.createElement('article')
  box.className = 'prose'
  box.innerHTML = DOMPurify.sanitize(parser.parse(dropFooter(source)))
  const used = {}
  for (const heading of $$('h1,h2,h3,h4', box)) {
    const slug = slugify(heading.textContent)
    used[slug] = (used[slug] ?? -1) + 1
    heading.id = 's-' + slug + (used[slug] ? '-' + used[slug] : '')
  }
  for (const link of $$('a[href]', box)) {
    const target = resolveLink(link.getAttribute('href'), id)
    link.setAttribute('href', target)
    if (/^https?:/.test(target)) { link.target = '_blank'; link.rel = 'noopener' }
  }
  for (const image of $$('img[src]', box)) image.src = resolveLink(image.getAttribute('src'), id)
  for (const table of $$('table', box)) wrap(table, 'wide')
  for (const quote of $$('blockquote', box)) {
    const first = quote.querySelector('p')?.firstChild
    const kind = first?.nodeType === 3 && /^\[!(\w+)\]\s*/.exec(first.data)
    if (!kind || !ALERTS[kind[1]]) continue
    first.data = first.data.slice(kind[0].length)
    quote.classList.add('alert')
    quote.insertAdjacentHTML('afterbegin', `<b class="kind">${ALERTS[kind[1]]}</b>`)
  }
  for (const code of $$('pre > code', box)) {
    if (code.classList.contains('language-mermaid')) { makeFigure(code); continue }
    const shell = wrap(code.parentNode, 'code')
    shell.insertAdjacentHTML('beforeend', '<button type="button" data-copy>复制</button>')
  }
  return box
}
const wrap = (node, className) => {
  const shell = Object.assign(document.createElement('div'), { className })
  node.replaceWith(shell)
  shell.append(node)
  return shell
}

const highlight = async box => {
  const blocks = $$('pre > code[class*="language-"]', box)
  if (!blocks.length) return
  await loadScript('highlight.min.js')
  for (const code of blocks) {
    const lang = /language-(\S+)/.exec(code.className)[1]
    if (hljs.getLanguage(lang)) code.innerHTML = hljs.highlight(code.textContent, { language: lang }).value
  }
}

// —— mermaid 图：滚动到附近才渲染 ——
const dark = matchMedia('(prefers-color-scheme: dark)')
const diagrams = new WeakMap()
let diagramCount = 0, diagramQueue = Promise.resolve()

const makeFigure = code => {
  const figure = Object.assign(document.createElement('figure'), { className: 'figure' })
  figure.innerHTML = '<div class="canvas"><p class="wait">图在载入…</p></div><button type="button" data-enlarge hidden>放大</button>'
  diagrams.set(figure, code.textContent)
  code.parentNode.replaceWith(figure)
}
const drawFigure = figure => diagramQueue = diagramQueue.then(async () => {
  if (!figure.isConnected) return
  const canvas = $('.canvas', figure), source = diagrams.get(figure)
  try {
    await loadScript('mermaid.min.js')
    mermaid.initialize({
      startOnLoad: false, securityLevel: 'strict', suppressErrorRendering: true, theme: 'base',
      flowchart: { useMaxWidth: false }, sequence: { useMaxWidth: false }, timeline: { useMaxWidth: false },
      themeVariables: {
        darkMode: dark.matches, fontFamily: getComputedStyle(document.body).fontFamily, fontSize: '15px',
        ...(dark.matches
          ? { background: '#0c1513', primaryColor: '#12463d', primaryTextColor: '#e4ece9', primaryBorderColor: '#6fb8a5', lineColor: '#a3b4ae', secondaryColor: '#3b4a1c', tertiaryColor: '#14211e', clusterBkg: '#14211e', clusterBorder: '#3a4f48', edgeLabelBackground: '#0c1513' }
          : { background: '#ffffff', primaryColor: '#e2f1ec', primaryTextColor: '#14211e', primaryBorderColor: '#00695a', lineColor: '#51625d', secondaryColor: '#e6f5c8', tertiaryColor: '#f5f8f7', clusterBkg: '#f5f8f7', clusterBorder: '#c3d1cc', edgeLabelBackground: '#ffffff' })
      }
    })
    const { svg } = await mermaid.render('diagram-' + ++diagramCount, source)
    if (!figure.isConnected) return // 渲染期间已经换页
    canvas.innerHTML = svg
    const drawing = $('svg', canvas), box = drawing.viewBox.baseVal
    drawing.style.maxWidth = 'none'
    figure.dataset.width = box.width
    fitFigure(figure)
    $('[data-enlarge]', figure).hidden = false
  } catch (error) {
    console.error(error)
    canvas.innerHTML = '<div><p>这张图没能画出来，下面是它的源码。</p><pre></pre></div>'
    $('pre', canvas).textContent = source
  }
})
// 略宽的图缩进版心；太宽的保持可读大小，横向滚动
const fitFigure = figure => {
  const drawing = $('.canvas svg', figure), canvas = $('.canvas', figure), natural = +figure.dataset.width
  if (!drawing || !natural) return
  const style = getComputedStyle(canvas)
  const room = canvas.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight)
  sizeSvg(drawing, Math.min(natural, Math.max(room, natural * .72)))
}
const sizeSvg = (svg, width) => {
  const box = svg.viewBox.baseVal
  svg.setAttribute('width', width)
  svg.setAttribute('height', width * box.height / box.width)
}
const nearby = new IntersectionObserver(entries => {
  for (const entry of entries) if (entry.isIntersecting) { nearby.unobserve(entry.target); drawFigure(entry.target) }
}, { rootMargin: '600px' })

const zoom = $('#zoom')
let zoomWidth = 0
const setZoom = width => {
  const svg = $('.canvas svg', zoom)
  zoomWidth = Math.min(8000, Math.max(160, width))
  sizeSvg(svg, zoomWidth)
}
const fitZoom = () => {
  const box = $('.canvas svg', zoom).viewBox.baseVal, canvas = $('.canvas', zoom)
  setZoom(Math.min(canvas.clientWidth - 40, (canvas.clientHeight - 40) * box.width / box.height))
}
const openZoom = figure => {
  // 连同 id 一起移入弹层，关闭后放回，避免重复 id 使箭头样式失效
  const svg = $('.canvas svg', figure)
  $('.canvas', zoom).replaceChildren(svg)
  zoom.showModal()
  fitZoom()
  zoom.addEventListener('close', () => { $('.canvas', figure).replaceChildren(svg); fitFigure(figure) }, { once: true })
}

// —— 首页 ——
const nextItem = () => byId[state.last] && !isDone(state.last) ? byId[state.last] : items.find(item => !isDone(item.id))
const stop = item => `<a class="stop${doneClass(item.id)}" href="${href(item.id)}" data-stop="${item.id}"${isDone(item.id) ? ' title="已学完"' : ''}><i class="dot"></i><span>${esc(item.short)} <time>${item.year}</time></span></a>`

const showHome = () => {
  document.title = 'AlgoLearning 算法地图'
  const next = nextItem(), done = countDone(items)
  main.innerHTML = `
<section class="map"><div class="inner">
  <div class="intro"><div><h1>算法地图</h1>
    <p>${families.length} 个家族，${items.length} 个算法，点名字开始读。<span class="wide-only">从左到右按出现年份排开，连线表示讲解里提到的关联。</span>${done ? `已学完 ${done} 篇，实心圆点就是。` : '学完的会变成实心圆点。'}</p></div>
    ${next ? `<a class="go" href="${href(next.id)}">${done || state.last ? '继续' : '从这里开始'}：${esc(next.short)}</a>` : ''}</div>
  <div class="lanes"><svg aria-hidden="true"></svg>
    <div class="lane years" aria-hidden="true"><span></span>${YEARS.map(([label]) => `<span>${label}</span>`).join('')}</div>
    ${families.map(family => `<div class="lane"><h2><a href="${href(family.id)}">${esc(family.name)}</a><small>${countDone(family.items)} / ${family.items.length}</small></h2>
      ${YEARS.map(([, from, to]) => `<div class="cell">${family.items.filter(item => item.year >= from && item.year <= to).sort((a, b) => a.year - b.year).map(stop).join('')}</div>`).join('')}</div>`).join('')}
  </div>
  <p class="tip" aria-live="off"></p>
</div></section>
<section class="home"><div class="inner">
  <h2>推荐路线</h2><p>时间有限时，挑一个想弄懂的问题，按顺序读。</p>
  <ol class="routes">${routes.map(route => `<li><strong>${esc(route.goal)}</strong><ol class="steps">${route.steps.filter(id => byId[id]).map(id => `<li><a class="tick${doneClass(id)}" href="${href(id)}">${esc(byId[id].short)}</a></li>`).join('')}</ol></li>`).join('')}</ol>
  <h2>全部算法</h2><p>同一家族内按建议的阅读顺序排列。</p>
  ${families.map(family => shelf(family)).join('')}
</div></section>`
  bindMap()
}
const rows = family => `<ul class="rows">${family.items.map(item => `<li><a href="${href(item.id)}"><b class="tick${doneClass(item.id)}">${esc(item.title)}</b><span>${esc(item.summary)}</span></a></li>`).join('')}</ul>`
const shelf = family => `<section class="shelf"><h3><a href="${href(family.id)}">${esc(family.name)}</a><span>已学 ${countDone(family.items)} / ${family.items.length}</span></h3>${rows(family)}</section>`

const TIP = '把指针移到一个算法上，看它和谁有关。'
let drawLinks = () => {}
const bindMap = () => {
  const lanes = $('.lanes'), svg = $('svg', lanes), tip = $('.tip')
  const stops = Object.fromEntries($$('[data-stop]', lanes).map(node => [node.dataset.stop, node]))
  const links = new Map()
  for (const item of items) for (const other of item.related) if (stops[other]) links.set([item.id, other].sort().join('|'), [item.id, other])
  drawLinks = () => {
    if (!svg.isConnected || !svg.clientWidth) return
    const frame = lanes.getBoundingClientRect()
    const at = id => {
      const dot = $('.dot', stops[id]).getBoundingClientRect()
      return { left: dot.x - frame.x, right: stops[id].getBoundingClientRect().right - frame.x, y: dot.y + dot.height / 2 - frame.y }
    }
    svg.innerHTML = [...links].map(([key, [from, to]]) => {
      const [a, b] = [at(from), at(to)].sort((one, two) => one.left - two.left)
      // 同一列的两站从左侧绕行，不同列的从前一站文字右侧接到后一站圆点，都不压住文字
      const d = b.left - a.left < 30
        ? `M${a.left} ${a.y}C${a.left - 34} ${a.y} ${b.left - 34} ${b.y} ${b.left} ${b.y}`
        : `M${a.right} ${a.y}C${(a.right + b.left) / 2} ${a.y} ${(a.right + b.left) / 2} ${b.y} ${b.left} ${b.y}`
      return `<path data-link="${key}" d="${d}"/>`
    }).join('')
  }
  drawLinks()
  tip.textContent = TIP
  const focus = id => {
    const near = new Set([id])
    for (const path of $$('path', svg)) {
      const pair = path.dataset.link.split('|'), on = pair.includes(id)
      path.classList.toggle('on', on)
      if (on) pair.forEach(other => near.add(other))
    }
    lanes.classList.toggle('focus', !!id)
    for (const key in stops) stops[key].classList.toggle('near', !!id && near.has(key))
    if (!id) { tip.textContent = TIP; return }
    near.delete(id)
    tip.innerHTML = `<b>${esc(byId[id].title)}</b>（${esc(byId[id].time)}）　${esc(byId[id].summary)}${near.size ? `<br>关联：${[...near].map(key => esc(byId[key].short)).join('、')}` : ''}`
  }
  const over = event => { const node = event.target.closest('[data-stop]'); if (node) focus(node.dataset.stop) }
  lanes.addEventListener('pointerover', over)
  lanes.addEventListener('focusin', over)
  lanes.addEventListener('pointerleave', () => focus(''))
  lanes.addEventListener('focusout', () => focus(''))
}

// —— 阅读页 ——
const sidebar = id => `<button id="side-toggle" type="button" aria-expanded="false" aria-controls="side">全部算法</button>
<nav class="side" id="side" aria-label="算法目录">${families.map(family => {
  const open = id === family.id || id.startsWith(family.id + '/')
  return `<details${open ? ' open' : ''}><summary>${esc(family.name)}</summary><ul>
<li><a href="${href(family.id)}"${id === family.id ? ' aria-current="page"' : ''}>家族概览</a></li>
${family.items.map(item => `<li><a class="${doneClass(item.id).trim()}" href="${href(item.id)}"${item.id === id ? ' aria-current="page"' : ''} data-side="${item.id}"><i class="dot"></i>${esc(item.short)}</a></li>`).join('')}</ul></details>`
}).join('')}</nav>`

const tocList = (box, id) => {
  const heads = $$('h2,h3', box).filter(heading => !heading.closest('details'))
  return heads.length < 2 ? '' : `<ul>${heads.map(heading => `<li${heading.tagName === 'H3' ? ' class="sub"' : ''}><a href="${esc(href(id, heading.id.slice(2)))}" data-head="${esc(heading.id)}">${esc(plain(heading))}</a></li>`).join('')}</ul>`
}
const plain = node => {
  const copy = node.cloneNode(true)
  $$('.katex-mathml', copy).forEach(part => part.remove())
  return copy.textContent
}

const showDoc = async (id, slug) => {
  const mine = ++visit
  const family = families.find(entry => entry.id === id)
  const item = byId[id]
  const file = family ? id + '/README' : id
  main.innerHTML = `<div class="read">${sidebar(id)}<div class="sheet"><p class="wait">正在载入…</p></div></div>`
  const sheet = $('.sheet')
  let box
  try {
    const [source] = await Promise.all([
      // 家族综述可以没有，这时只列出文章
      loadDoc(file).catch(error => { if (family && error.status === 404) return `# ${family.name}\n`; throw error }),
      loadParser()
    ])
    if (mine !== visit) return
    box = renderDoc(source, file)
  } catch (error) {
    if (mine !== visit) return
    console.error(error)
    document.title = '没有打开 · AlgoLearning'
    settled = true
    sheet.innerHTML = `<div class="prose"><h1>${error.status === 404 ? '没有这篇文章' : '文章没有载入'}</h1><p>${error.status === 404 ? '地址可能写错了，或者文章已经移动。' : '请检查网络后刷新页面。'}</p><p><a href="#/">回到算法地图</a></p></div>`
    return
  }
  document.title = ($('h1', box)?.textContent ?? id) + ' · AlgoLearning'
  if (family) box.insertAdjacentHTML('beforeend', `<h2 id="s-本家族的算法">本家族的算法</h2>${rows(family)}`)
  const toc = tocList(box, id)
  if (toc) {
    const inline = document.createElement('details')
    inline.className = 'inline-toc'
    inline.innerHTML = '<summary>本页内容</summary>' + toc
    const first = $('h2', box)
    first.before(inline)
  }
  if (item) {
    state.last = id
    save()
    const at = items.indexOf(item), before = items[at - 1], after = items[at + 1]
    box.insertAdjacentHTML('beforeend', `<div class="finish"><button type="button" data-finish="${id}"></button><a href="${REPO}/blob/main/docs/${id}.md" target="_blank" rel="noopener">在 GitHub 上查看原文件</a></div>
<nav class="turn" aria-label="翻页">${before ? `<a href="${href(before.id)}"><small>上一篇</small>${esc(before.short)}</a>` : ''}${after ? `<a href="${href(after.id)}"><small>下一篇</small>${esc(after.short)}</a>` : ''}</nav>`)
    paintFinish($('[data-finish]', box))
  }
  sheet.replaceChildren(box)
  if (toc) sheet.insertAdjacentHTML('beforeend', `<nav class="toc" aria-label="本页内容"><p>本页内容</p>${toc}</nav>`)
  $('#side [aria-current]')?.scrollIntoView({ block: 'nearest' })
  $$('.figure', box).forEach(figure => nearby.observe(figure))
  highlight(box).catch(console.error)
  markHeading()
  settle(slug)
}
const paintFinish = button => {
  const done = isDone(button.dataset.finish)
  button.setAttribute('aria-pressed', done)
  button.textContent = done ? '已学完，点此撤销' : '标记为学完'
}
const markHeading = () => {
  const links = $$('.toc a')
  if (!links.length) return
  let current = links[0]
  for (const link of links) {
    const heading = document.getElementById(link.dataset.head)
    if (heading && heading.getBoundingClientRect().top < 130) current = link
  }
  links.forEach(link => link.classList.toggle('on', link === current))
}

// —— 搜索：第一次打开时读取全部正文 ——
const search = $('#search'), field = $('#search-input')
let sections, sectionsLoading
const loadSections = () => sectionsLoading ??= (async () => {
  const targets = [
    ...items.map(item => [item.id, item.id, item.short]),
    ...families.map(family => [family.id, family.id + '/README', family.name]),
    ['genealogy', 'genealogy', '算法谱系']
  ]
  const results = await Promise.all(targets.map(async ([id, file, name]) => {
    const text = await loadDoc(file).catch(error => error.status === 404 ? '' : null)
    if (text === null) return null
    const used = {}
    return dropFooter(text).replace(/```mermaid[\s\S]*?```/g, '').split(/^(?=#{1,4} )/m).map(part => {
      const [, title = '', body = ''] = /^#{1,4} (.*)\n?([\s\S]*)$/.exec(part) ?? []
      const clean = strip(title), base = slugify(clean)
      used[base] = (used[base] ?? -1) + 1
      return { id, name, title: clean, slug: base + (used[base] ? '-' + used[base] : ''), body: strip(body) }
    }).filter(part => part.title)
  }))
  sections = results.filter(Boolean).flat()
  if (results.includes(null)) sectionsLoading = undefined // 有文章没载入，下次打开再试
})()
const strip = text => text.replace(/\[([^\]]*)\]\([^)]*\)/g, '$1').replace(/<[^>]+>|[`*|]|^[>#-]+ /gm, ' ').replace(/\s+/g, ' ').trim()

// 三个字母以内的缩写只从词首匹配，免得搜 EMA 时命中 TimeMAE
const pattern = word => (/^[a-z\d]{1,3}$/i.test(word) ? '(?<![a-z\\d])' : '') + word.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
const mark = (text, words) => {
  let html = '', from = 0
  for (const match of text.matchAll(new RegExp(words.map(pattern).join('|'), 'gi'))) { html += esc(text.slice(from, match.index)) + `<mark>${esc(match[0])}</mark>`; from = match.index + match[0].length }
  return html + esc(text.slice(from))
}
const runSearch = () => {
  const words = field.value.trim().toLowerCase().split(/\s+/).filter(Boolean)
  const status = $('#search-status'), list = $('#search-results')
  list.innerHTML = ''
  if (!words.length) { status.textContent = '输入算法名、概念或一句话。多个词用空格隔开。'; return }
  const tests = words.map(word => new RegExp(pattern(word), 'i'))
  const has = text => tests.every(test => test.test(text))
  const hits = items.filter(item => has(item.title + ' ' + item.summary)).map(item => ({ url: href(item.id), name: item.title, text: item.summary }))
  const inText = (sections ?? []).filter(part => has(part.name + ' ' + part.title + ' ' + part.body) && tests.some(test => test.test(part.title + ' ' + part.body)) && !hits.some(hit => hit.name === part.title))
    .map(part => {
      const at = Math.max(0, Math.min(...tests.map(test => part.body.search(test)).filter(index => index >= 0), part.body.length) - 30)
      const start = at >= part.body.length - 30 ? 0 : at
      return { url: href(part.id, part.slug), name: `${part.name} › ${part.title}`, text: (start ? '…' : '') + part.body.slice(start, start + 120), rank: has(part.title) ? 0 : 1 }
    }).sort((a, b) => a.rank - b.rank)
  const all = [...hits, ...inText]
  status.textContent = all.length ? `找到 ${all.length} 处${all.length > 40 ? '，显示前 40 处' : ''}${sections ? '' : '，正文还在载入'}` : sections ? '没有找到。换个词，或少输几个字。' : '正在载入正文…'
  list.innerHTML = all.slice(0, 40).map(hit => `<li><a href="${esc(hit.url)}"><b>${mark(hit.name, words)}</b><small>${mark(hit.text, words)}</small></a></li>`).join('')
}
const openSearch = () => {
  if (search.open) return
  search.showModal()
  field.select()
  runSearch()
  loadSections().then(runSearch)
}

// —— 路由 ——
const scrolls = {}
let returning = false, shown = null, settled = false
const parseRoute = () => {
  const [path, query = ''] = location.hash.replace(/^#\/?/, '').split('?')
  let id = path
  try { id = decodeURIComponent(path) } catch { /* 保留原样，后面会显示“没有这篇文章” */ }
  id = id.replace(/\/README$/, '').replace(/\/$/, '')
  return { id, slug: new URLSearchParams(query).get('s') }
}
// 内容就位后决定停在哪里：后退回到原处，带小节的跳到小节，其余回到顶部
const settle = slug => {
  const target = slug && document.getElementById('s-' + slug)
  if (returning && scrolls[location.hash] !== undefined) scrollTo(0, scrolls[location.hash])
  else if (target) target.scrollIntoView()
  else scrollTo(0, 0)
  returning = false
  settled = true
}
const show = async () => {
  const { id, slug } = parseRoute()
  for (const link of $$('[data-nav]')) link.toggleAttribute('aria-current', link.dataset.nav === id)
  if (search.open) search.close()
  if (zoom.open) zoom.close()
  if (shown === id && id) { settle(slug); return }
  const first = shown === null
  shown = id
  if (!first) main.focus({ preventScroll: true })
  if (id && !/^[\w-]+(\/[\w.-]+)*$/.test(id)) { showDoc('not-found'); return }
  if (id) await showDoc(id, slug)
  else { visit++; showHome(); settle() }
}

document.addEventListener('click', event => {
  const target = event.target.closest('a,button')
  if (!target) return
  if (target.id === 'skip') { event.preventDefault(); main.focus(); return }
  if (target.matches('a[href^="#/"]')) {
    // 再次点击当前小节时地址不变，浏览器不会触发换页
    if (target.getAttribute('href') === location.hash) { event.preventDefault(); if (search.open) search.close(); settle(parseRoute().slug) }
    return
  }
  if (target.id === 'search-open') openSearch()
  if (target.id === 'side-toggle') target.setAttribute('aria-expanded', $('#side').classList.toggle('open'))
  if (target.matches('[data-enlarge]')) openZoom(target.closest('.figure'))
  if (target.dataset.zoom === 'in') setZoom(zoomWidth * 1.3)
  if (target.dataset.zoom === 'out') setZoom(zoomWidth / 1.3)
  if (target.dataset.zoom === 'fit') fitZoom()
  if (target.matches('[data-copy]')) {
    navigator.clipboard.writeText($('code', target.parentNode).textContent).then(() => '已复制', () => '复制失败').then(text => {
      target.textContent = text
      setTimeout(() => { target.textContent = '复制' }, 1600)
    })
  }
  if (target.dataset.finish) {
    const id = target.dataset.finish
    state.done = isDone(id) ? state.done.filter(other => other !== id) : [...state.done, id]
    save()
    paintFinish(target)
    $(`[data-side="${id}"]`)?.classList.toggle('done', isDone(id))
  }
})
for (const dialog of [search, zoom]) dialog.addEventListener('click', event => { if (event.target === dialog) dialog.close() })
field.addEventListener('input', runSearch)
field.addEventListener('keydown', event => {
  if (event.key !== 'Enter' || event.isComposing) return
  event.preventDefault()
  $('#search-results a')?.click()
})
document.addEventListener('keydown', event => {
  if (event.key === '/' && !event.ctrlKey && !event.metaKey && !event.altKey && !event.target.closest('input,textarea')) { event.preventDefault(); openSearch() }
})
let ticking = false
addEventListener('scroll', () => {
  if (settled) scrolls[location.hash] = scrollY // 换页途中的滚动不算
  if (ticking) return
  ticking = true
  requestAnimationFrame(() => { ticking = false; markHeading() })
}, { passive: true })
let resizing
addEventListener('resize', () => { clearTimeout(resizing); resizing = setTimeout(() => { drawLinks(); $$('.figure').forEach(fitFigure) }, 120) })
dark.addEventListener('change', () => $$('.figure').forEach(figure => { if (figure.dataset.width) drawFigure(figure) }))

history.scrollRestoration = 'manual'
let clicked = false
document.addEventListener('click', event => { const link = event.target.closest('a[href^="#/"]'); if (link && link.getAttribute('href') !== location.hash) clicked = true }, true)
addEventListener('hashchange', () => { settled = false; returning = !clicked; clicked = false; show() })

fetch('site/catalog.json', { cache: 'no-cache' }).then(response => {
  if (!response.ok) throw new Error('HTTP ' + response.status)
  return response.json()
}).then(data => {
  ({ families, routes } = data)
  items = families.flatMap(family => family.items)
  byId = Object.fromEntries(items.map(item => [item.id, item]))
  return show()
}).catch(error => {
  console.error(error)
  main.innerHTML = `<p class="wait">目录没有载入，请刷新页面。也可以到 <a href="${REPO}">GitHub</a> 上阅读。</p>`
})
