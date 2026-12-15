// 器械包：load 事件后懒加载（守 3G 首屏，与教练包同范式）。
// 把选择器从回落集升级为后端目录（≥100 项）＋搜索；目录与缺件别名表同源。
// 点击/回填走 index 的 menu 委托与现查逻辑，本包只负责装配与过滤。
(async () => {
  try {
    const d = await (await fetch('/api/equipment-catalog')).json();
    if (Array.isArray(d.options) && d.options.length >= 100) equipmentOptions = d.options;
  } catch (e) {}
  const menu = document.querySelector('.sel[data-for="equipment-tags"] .sel-menu');
  if (!menu) return;
  const initial = new Set(getTags('equipment-tags'));
  menu.innerHTML =
    '<input class="sel-search" type="search" placeholder="搜索器械，如：凳 / 绳索" aria-label="搜索器械">' +
    '<p class="sel-count" aria-live="polite"></p>' +
    equipmentOptions.map(v =>
      `<button type="button" role="option" data-val="${v}" class="sel-opt${initial.has(v) ? ' on' : ''}"><span class="tick">✓</span>${v}</button>`).join('');
  const input = menu.querySelector('.sel-search');
  const count = menu.querySelector('.sel-count');
  const refresh = () => {
    const q = input.value.trim();
    let shown = 0;
    for (const o of menu.querySelectorAll('.sel-opt')) if (!(o.hidden = !(!q || o.dataset.val.includes(q)))) shown++;
    count.textContent = shown
      ? `共 ${equipmentOptions.length} · 已选 ${getTags('equipment-tags').length}` + (q ? ` · 匹配 ${shown}` : '')
      : '没有匹配的器械，换个关键词试试。';
  };
  input.addEventListener('input', refresh);
  input.addEventListener('click', e => e.stopPropagation());
  document.getElementById('equipment-tags').addEventListener('change', refresh);
  refresh();
})();