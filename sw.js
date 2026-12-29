// Outfit Picker service worker: makes the app work offline.
// The page itself is fetched fresh when online (so updates show up quickly)
// and falls back to the saved copy when offline.
const CACHE = 'outfit-picker-v3';
const AI = 'outfit-picker-ai-v1'; // the big cut-out files; kept across app updates
const SHELL = ['./', './index.html', './manifest.webmanifest', './icons/icon-192.png', './icons/icon-512.png'];

self.addEventListener('install', e => {
  self.skipWaiting();
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL.map(u => new Request(u, { cache: 'reload' })))));
});

self.addEventListener('activate', e => {
  e.waitUntil((async () => {
    for (const k of await caches.keys()) if (k.startsWith('outfit-picker-') && k !== CACHE && k !== AI) await caches.delete(k);
    await self.clients.claim();
  })());
});

self.addEventListener('message', e => { if (e.data === 'skip') self.skipWaiting(); });

// These headers let the smart cut-out use several processor cores.
function multicore(res) {
  if (!res || !res.status || res.type === 'opaque') return res;
  const h = new Headers(res.headers);
  h.set('Cross-Origin-Opener-Policy', 'same-origin');
  h.set('Cross-Origin-Embedder-Policy', 'credentialless');
  h.set('Cross-Origin-Resource-Policy', 'same-origin');
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
}

self.addEventListener('fetch', e => {
  const req = e.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);

  // App page: network first (fresh updates), saved copy when offline.
  if (req.mode === 'navigate') {
    e.respondWith((async () => {
      const cache = await caches.open(CACHE);
      try {
        const ctrl = new AbortController();
        const t = setTimeout(() => ctrl.abort(), 4000);
        const res = await fetch(req, { signal: ctrl.signal });
        clearTimeout(t);
        if (res.ok) cache.put('./index.html', res.clone());
        return multicore(res);
      } catch {
        return multicore((await cache.match('./index.html')) || (await cache.match('./'))) || Response.error();
      }
    })());
    return;
  }

  // Google Fonts: keep a copy so the pixel and western fonts work offline.
  if (url.hostname === 'fonts.googleapis.com' || url.hostname === 'fonts.gstatic.com') {
    e.respondWith((async () => {
      const cache = await caches.open(CACHE);
      const hit = await cache.match(req);
      if (hit) return hit;
      try { const res = await fetch(req); cache.put(req, res.clone()); return res; }
      catch { return Response.error(); }
    })());
    return;
  }

  if (url.origin !== location.origin) return;

  // Cut-out files never change within a version folder. The page stores the
  // big .bin parts itself; the small scripts are served from the same cache.
  if (url.pathname.includes('/ai/')) {
    if (url.pathname.endsWith('.bin')) return;
    e.respondWith((async () => {
      const cache = await caches.open(AI);
      const hit = await cache.match(url.href);
      if (hit) return multicore(hit);
      const res = await fetch(req);
      if (res.ok) cache.put(url.href, res.clone());
      return multicore(res);
    })());
    return;
  }

  // Other files from this site: saved copy first, refreshed in the background.
  e.respondWith((async () => {
    const cache = await caches.open(CACHE);
    const hit = await cache.match(req);
    const net = fetch(req).then(res => { if (res.ok) cache.put(req, res.clone()); return res; }).catch(() => null);
    return hit || (await net) || Response.error();
  })());
});
