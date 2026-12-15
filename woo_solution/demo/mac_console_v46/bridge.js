// Bound foreground and iframe reads together, including body transfers. Keep
// the state request ahead of queued photos and discard stale queued reads.
const readPool = (() => {
  const active = new Set(), queue = [];
  function pump() {
    while (active.size < 3 && queue.length) {
      const job = queue.shift();
      if (job.controller.signal.aborted) continue;
      active.add(job);
      const options = {cache:"no-store", redirect:"error", signal:job.controller.signal};
      if (job.retry) options.headers = {"X-TB4-Refresh":"1"};
      fetch(job.path, options).then(response => {
        if (!response.ok) throw Error();
        return job.path.endsWith(".png") || job.path.includes(".png?")
          ? response.blob() : response.json();
      }).then(job.resolve,job.reject).finally(() => {
        clearTimeout(job.timer);
        active.delete(job);
        pump();
      });
    }
  }
  function read(path, controller = new AbortController(), retry = false) {
    const panel = path === "/_ctl/state";
    return new Promise((resolve,reject) => {
      if (controller.signal.aborted || (!panel && queue.length >= 8)) return reject(Error());
      const job = {path, controller, retry, resolve, reject};
      job.timer = setTimeout(() => controller.abort(), panel ? 6000 : 8500);
      controller.signal.addEventListener("abort", () => {
        clearTimeout(job.timer);
        const i = queue.indexOf(job);
        if (i >= 0) queue.splice(i,1);
        reject(Error());
      }, {once:true});
      if (panel) queue.unshift(job);
      else queue.push(job);
      pump();
    });
  }
  function cancel() {
    for (const job of [...queue,...active]) job.controller.abort();
  }
  return {read,cancel};
})();

// A sandboxed frame has an opaque origin. Give it a tiny GET-only channel,
// never a credential, general URL fetch, same-origin privilege or CORS exception.
window.addEventListener("message", async event => {
  const frame = document.querySelector('iframe[src="/dash/"]');
  if (!frame || event.source !== frame.contentWindow || event.origin !== "null") return;
  if (event.data === "reload-monitor") { frame.src = "/dash/"; return; }
  if (event.ports.length !== 1) return;
  const port = event.ports[0];
  const retry = typeof event.data === "string" && /^retry:\/_ctl\/photo\/[0-9]{8}_[0-9]{6}\/[0-9]{1,5}\.png$/.test(event.data);
  const path = retry ? event.data.slice(6) : event.data;
  if (typeof path !== "string" || !/^\/(?:dash\/(?:state\.json|map\.png\?v=[0-9]{1,12})|_ctl\/(?:dash-ready|photo\/[0-9]{8}_[0-9]{6}\/[0-9]{1,5}\.png))$/.test(path)) {
    port.close();
    return;
  }
  try {
    port.postMessage(await readPool.read(path, new AbortController(), retry));
  } catch {
    port.postMessage(null);
  } finally {
    port.close();
  }
});
