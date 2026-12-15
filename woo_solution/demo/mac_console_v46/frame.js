function monitorRead(path) {
  return new Promise((resolve,reject) => {
    const channel = new MessageChannel();
    const timeout = setTimeout(() => {channel.port1.close(); reject(Error());}, 9000);
    channel.port1.onmessage = ({data}) => {
      channel.port1.close();
      clearTimeout(timeout);
      if (data === null) reject(Error());
      else resolve(data);
    };
    parent.postMessage(path, "*", [channel.port2]);
  });
}
async function readImage(image, path) {
  const blob = await monitorRead(path);
  const url = URL.createObjectURL(blob);
  const release = () => URL.revokeObjectURL(url);
  image.addEventListener("load", release, {once:true});
  image.addEventListener("error", release, {once:true});
  image.src = url;
}
// Keep photo transfers from occupying all browser connections during an emergency.
let still = Promise.resolve();
function photos(data) {
  const ids = data.confirmed_photos || [];
  const run = data.run_name;
  const count = document.getElementById("shotCount");
  count.textContent = ids.length + "/3";
  count.className = "tag " + (ids.length >= 3 ? "ok" : ids.length ? "info" : "muted");
  document.querySelectorAll(".shot").forEach((slot, i) => {
    const id = ids[i];
    const path = Number.isInteger(id) ? "/_ctl/photo/"+run+"/"+id+".png" : "";
    if (slot.dataset.url === path) return;
    if (slot.dataset.url !== undefined && slot.dataset.url !== path) delete slot.dataset.retry;
    slot.dataset.url = path;
    const cap = document.createElement("figcaption");
    cap.textContent = String(i+1).padStart(2,"0") + (path ? " · ID "+id : " · 대기");
    const label = document.createElement("span");
    label.textContent = path ? "사진 수신 중" : "확정 대기";
    slot.replaceChildren(label,cap);
    slot.classList.remove("zoom");
    for (const name of ["tabindex","role","aria-label","aria-expanded"]) slot.removeAttribute(name);
    slot.dataset.state = path ? "loading" : "empty";
    if (!path) return;
    const image = new Image();
    image.alt = "확정 마커 ID " + id;
    image.onload = () => {
      if (!label.isConnected) return;
      delete slot.dataset.retry;
      label.replaceWith(image);
      slot.dataset.state = "ready";
      slot.tabIndex = 0;
      slot.setAttribute("role","button");
      slot.setAttribute("aria-expanded","false");
      slot.setAttribute("aria-label",cap.textContent + " 사진 크게 보기");
    };
    image.onerror = () => {
      if (!label.isConnected) return;
      if (image.src) slot.dataset.retry = path;
      label.textContent = "사진 대기 · 재시도";
      slot.dataset.state = "retry";
      setTimeout(() => {if (label.isConnected) delete slot.dataset.url;}, 5000);
    };
    const request = slot.dataset.retry === path ? "retry:" + path : path;
    still = still.then(() => label.isConnected && readImage(image,request)).catch(image.onerror);
  });
}
// Enlarge an already received photo in place: no new read, element or object URL.
function shotZoom(slot) {
  const open = document.querySelector(".shot.zoom");
  if (open) {
    open.classList.remove("zoom");
    open.setAttribute("aria-expanded","false");
  }
  if (!slot || slot === open || slot.dataset.state !== "ready") return;
  slot.classList.add("zoom");
  slot.setAttribute("aria-expanded","true");
  slot.focus();
}
document.addEventListener("click", event => {
  const slot = event.target instanceof Element ? event.target.closest(".shot[role=button]") : null;
  if (slot || document.querySelector(".shot.zoom")) shotZoom(slot);
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape") shotZoom(null);
  else if ((event.key === "Enter" || event.key === " ") && event.target instanceof Element
           && event.target.matches(".shot[role=button]")) {
    event.preventDefault();
    shotZoom(event.target);
  }
});
