"use strict";
// Web gán nhãn hộc: khoanh đa giác từng hộc trên video, nhãn gắn lên vỏ quả (server: web_to_vung.py).

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const W = 960, H = 720;

const st = {
  info: null,            // /api/lan_quet
  khung: {1: [], 2: []}, // vong -> [{o, theta}]
  vong: 1, idx: 0,
  phat: false, tGoc: 0,
  cheDo: "khoanh", soChon: null, de: false, co: 12,
  tuongPhan: false, anMau: false, goiY: false,
  chon: null,            // so hoc dang chon (che do Chon)
  v: 0,                  // phien ban nhan tren server
  thongKe: null,
  poly: [],              // da giac dang ve (px 960x720)
  net: null,             // net co dang ve {pts, loai}
  keo: null,             // dang keo (pan / ve tu do)
  chuot: null,           // vi tri chuot (px anh)
  zoom: 1, ox: 0, oy: 0,
  dsLanQuet: [],
  choChonSo: null,       // da giac cho chon so
};
const anh = new Map();      // "ten/v/o" -> Image (960)
const anhGoc = new Map();   // "ten/v/o" -> Image (do phan giai goc)
const lop = new Map();      // "v/o" -> {v, img, nhan, dang}
const ranh = new Map();     // "v/o" -> polylines
let voImg = null, voV = -1;

// ------------------------------------------------------------------ tien ich
async function api(path, body) {
  const opt = body === undefined ? {} : {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)};
  const r = await fetch(path, opt);
  let j = null;
  try { j = await r.json(); } catch (e) { /* khong phai json */ }
  if (!r.ok) throw new Error((j && j.loi) || `${r.status} ${r.statusText}`);
  return j;
}
function bao(chu, loi = false, ms = 3500) {
  const d = document.createElement("div");
  d.textContent = chu;
  if (loi) d.className = "loi";
  $("#bao").appendChild(d);
  setTimeout(() => d.remove(), ms);
}
function hoi(chu, nut, oNhap = false) {
  // hop thoai: tra ve Promise(gia tri nut hoac null); oNhap -> {nut, chu}
  return new Promise((res) => {
    $("#hop-chu").textContent = chu;
    let inp = null;
    if (oNhap) {
      inp = document.createElement("input");
      inp.placeholder = oNhap;
      $("#hop-chu").appendChild(inp);
    }
    const hn = $("#hop-nut");
    hn.innerHTML = "";
    for (const [nhan, gt, lop_] of nut) {
      const b = document.createElement("button");
      b.textContent = nhan;
      if (lop_) b.className = lop_;
      b.onclick = () => { $("#hop").hidden = true; res(oNhap ? {nut: gt, chu: inp.value} : gt); };
      hn.appendChild(b);
    }
    $("#hop").hidden = false;
    (inp || hn.lastChild).focus();
  });
}
const mauSo = (so) => so >= 1 && so <= 9 && st.info ? `rgb(${st.info.mau[so - 1].join(",")})` : "#999";
const hienThi = (so) => (so === 0 ? "?" : String(so));
const khungHt = () => st.khung[st.vong][st.idx];
const ten = () => st.info && st.info.ten;
function moAnh(src) {
  return new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; });
}

// ------------------------------------------------------------------ hang doi
async function taiDanhSach() {
  const dot = $("#chon-dot").value;
  st.dsLanQuet = await api(`/api/danh_sach?dot=${dot}`);
  veDanhSach();
}
function trangThaiLq(r) {
  if (r.da_gan === "loai" || r.trang_thai === "loai") return ["✗", "ic-loai", "loại"];
  if (r.da_gan.startsWith("xong") || r.trang_thai === "xong") return ["✓", "ic-xong", "xong"];
  if (r.trang_thai === "de_sau") return ["⏸", "ic-sau", "để sau"];
  if (r.phu) return ["◔", "ic-dang", "đang làm"];
  return ["·", "", ""];
}
function veDanhSach() {
  const ul = $("#ds-lan-quet");
  ul.innerHTML = "";
  let xong = 0;
  for (const r of st.dsLanQuet) {
    const [ic, lp, tt] = trangThaiLq(r);
    if (tt === "xong" || tt === "loại") xong++;
    const li = document.createElement("li");
    if (st.info && st.info.stt === r.stt) li.classList.add("dang");
    const ngay = `${r.ngay.slice(0, 2)}/${r.ngay.slice(2, 4)}`;
    const phu = r.phu != null ? `${r.so_khung_train || 0}/6 khung train` : (r.dien_san === "co" ? "có nhãn rãnh plan_1" : "");
    const cam = r.cam === "CAM_DUOI" ? `<span class="cam duoi" title="CAM_DUOI: nhìn từ dưới lên">dưới</span>`
      : `<span class="cam tren" title="CAM_TREN: nhìn từ trên xuống">trên</span>`;
    li.innerHTML = `<span class="${lp}">${ic}</span><span class="ten">${r.qua} <small>${ngay}</small> ${cam}</span>` +
      `<span class="gt">GT ${r.gt}${+r.hoc_nho ? ` · ${r.hoc_nho} nhỏ` : ""}</span><span class="phu-nho">#${r.stt} ${tt ? "· " + tt : ""} ${phu ? "· " + phu : ""}</span>`;
    li.onclick = () => moLanQuet(r.stt);
    ul.appendChild(li);
  }
  $("#tien-do").textContent = `${xong}/${st.dsLanQuet.length} xong`;
  $("#thanh-tien-do").style.width = `${st.dsLanQuet.length ? 100 * xong / st.dsLanQuet.length : 0}%`;
}

async function moLanQuet(stt) {
  if (st.poly.length && !(await hoi("Đa giác đang vẽ dở sẽ bị bỏ. Mở lần quét khác?", [["Mở", true, "chinh"], ["Ở lại", false]]))) return;
  dungPhat();
  const dot = $("#chon-dot").value || null;
  try {
    let j = await api("/api/mo", {stt, dot});
    if (j.dang_nap) {
      $("#dang-nap").hidden = false;
      while (true) {
        await new Promise((r) => setTimeout(r, 1000));
        const t = await api("/api/trang_thai");
        if (t.loi) throw new Error(t.loi);
        if (t.san_sang) break;
        $("#dang-nap-chu").textContent = `Đang nạp video #${stt}… ${t.giay || 0} s (lần đầu cần tính cache thì ~1 phút)`;
      }
      j = await api("/api/mo", {stt, dot});
    }
    nhanThongTin(j.thong_tin);
  } catch (e) {
    bao("Không mở được: " + e.message, true, 8000);
  } finally {
    $("#dang-nap").hidden = true;
  }
}

function nhanThongTin(info) {
  st.info = info;
  datSoChon(null);                                          // khong mang so gan san / De sang lan quet khac
  st.de = false; $("#de").checked = false;
  st.khung = {1: [], 2: []};
  for (const [v, o, th, fi] of info.khung) (st.khung[v] = st.khung[v] || []).push({o, theta: th, fi});
  for (const v in st.khung) st.khung[v].sort((a, b) => a.theta - b.theta);
  anh.clear(); anhGoc.clear(); lop.clear(); ranh.clear(); voV = -1;
  st.vong = 1; st.idx = 0; st.poly = []; st.chon = null; st.zoom = 1; st.ox = st.oy = 0;
  st.v = info.v; st.thongKe = info.thong_ke;
  $("#trong").hidden = true;
  $("#goi-y").disabled = !info.co_goi_y;
  $("#tt-lan-quet").innerHTML = `<b>${info.qua}</b> ${info.ngay} · ${info.cam} · <b>GT ${info.gt ?? "?"} hộc</b>` +
    `${info.gt_nho ? ` (${info.gt_nho} nhỏ)` : ""} · fold ${info.fold ?? "-"}` +
    (info.goc_nguon === "anh" ? "" : ` · <span style="color:var(--nguy)">${info.goc_nguon === "cu" ? "góc cũ (chưa đo lại)" :
      info.goc_nguon === "camera kia" ? "góc mượn camera kia" : "góc không chắc"}</span>`);
  capNhatVong();
  napTruocAnh();
  veBenPhai();
  taiThaoTac();
  veDanhSach();
  ve();
}

// ------------------------------------------------------------------ khung / anh
function capNhatVong() {
  $$(".vong").forEach((b) => b.classList.toggle("dang", +b.dataset.vong === st.vong));
  $$(".vong").forEach((b) => (b.disabled = !st.khung[+b.dataset.vong] || !st.khung[+b.dataset.vong].length));
  $("#tua").max = Math.max(0, st.khung[st.vong].length - 1);
  $("#tua").value = st.idx;
}
function urlAnh(v, o) { return `/api/anh/${ten()}/${v}/${o}.jpg`; }
function layAnh(v, o) {
  const k = `${ten()}/${v}/${o}`;
  if (!anh.has(k)) {
    const i = new Image();
    i.onload = () => { if (khungHt() && khungHt().o === o && st.vong === v) ve(); };
    i.src = urlAnh(v, o);
    anh.set(k, i);
  }
  return anh.get(k);
}
function napTruocAnh() {
  // tai san toan bo khung 960 cua vong dang xem (4 luong)
  const ds = st.khung[st.vong].map((k) => k.o);
  let i = 0;
  const tenLq = ten();
  const chay = () => {
    if (i >= ds.length || ten() !== tenLq) return;
    const o = ds[i++];
    const im = layAnh(st.vong, o);
    if (im.complete) chay(); else { im.addEventListener("load", chay, {once: true}); im.addEventListener("error", chay, {once: true}); }
  };
  for (let t = 0; t < 4; t++) chay();
}
function layLop(v, o) {
  // lop mau nhan (theo phien ban st.v); tra ve ban cu trong luc tai ban moi
  const k = `${v}/${o}`;
  let e = lop.get(k);
  if (!e || (e.v !== st.v && !e.dang) || e.chon !== st.chon) {
    if (!e) { e = {v: -1, img: null, nhan: [], dang: false, chon: st.chon}; lop.set(k, e); }
    if (!e.dang) {
      e.dang = true;
      const chon = st.chon;
      const tenLq = ten();
      api(`/api/phu/${tenLq}/${v}/${o}${chon ? `?chon=${chon}` : ""}`).then(async (j) => {
        const img = await moAnh("data:image/png;base64," + j.png);
        if (ten() !== tenLq) return;
        Object.assign(e, {v: j.v, img, nhan: j.nhan, rieng: j.rieng, dang: false, chon});
        const kh = khungHt();
        if (kh && kh.o === o && st.vong === v) { ve(); veKhungNay(); }
      }).catch(() => { e.dang = false; });
    }
  }
  return e;
}
function napTruocLop() {
  // khi phat: tai san lop mau cho vai khung toi
  const ds = st.khung[st.vong];
  for (let d = 1; d <= 6; d++) { const k = ds[(st.idx + d) % ds.length]; if (k) layLop(st.vong, k.o); }
}
function layRanh(v, o) {
  const k = `${v}/${o}`;
  if (!ranh.has(k)) {
    ranh.set(k, []);
    api(`/api/ranh/${ten()}/${v}/${o}`).then((j) => { ranh.set(k, j); ve(); }).catch(() => {});
  }
  return ranh.get(k);
}
let henGoc = null;
function henAnhGoc() {
  // dung tren 1 khung > 0.5 s -> tai anh do phan giai goc de khoanh cho ro
  clearTimeout(henGoc);
  if (st.phat || !st.info) return;
  const kh = khungHt(), v = st.vong, tenLq = ten();
  henGoc = setTimeout(() => {
    const k = `${tenLq}/${v}/${kh.o}`;
    if (anhGoc.has(k)) return;
    anhGoc.set(k, null);
    moAnh(`/api/goc/${tenLq}/${v}/${kh.o}.jpg`).then((i) => {
      anhGoc.set(k, i);
      if (anhGoc.size > 6) anhGoc.delete(anhGoc.keys().next().value);
      ve();
    }).catch(() => anhGoc.delete(k));
  }, 500);
}

function toiKhung(idx, vong = st.vong) {
  if (!st.info) return;
  if (vong !== st.vong) { st.vong = vong; capNhatVong(); napTruocAnh(); }
  const n = st.khung[st.vong].length;
  st.idx = ((idx % n) + n) % n;
  $("#tua").value = st.idx;
  if (!st.phat && st.poly.length) { st.poly = []; bao("Đã bỏ đa giác vẽ dở (đổi khung)."); }
  henAnhGoc();
  ve();
}
function toiGoc(g, vong = st.vong) {
  const ds = st.khung[vong];
  let best = 0, bd = 1e9;
  ds.forEach((k, i) => { const d = Math.abs(((k.theta - g + 540) % 360) - 180); if (d < bd) { bd = d; best = i; } });
  toiKhung(best, vong);
}

// ------------------------------------------------------------------ phat
let rafId = null, tTruoc = 0;
function batPhat() {
  if (!st.info) return;
  if (st.poly.length) { bao("Khép hoặc hủy đa giác trước khi phát."); return; }
  st.phat = true; $("#phat").textContent = "⏸"; tTruoc = performance.now();
  const buoc = (t) => {
    if (!st.phat) return;
    const fps = +$("#toc-do").value;
    if (t - tTruoc >= 1000 / fps) { tTruoc = t; toiKhung(st.idx + 1); napTruocLop(); }
    rafId = requestAnimationFrame(buoc);
  };
  rafId = requestAnimationFrame(buoc);
}
function dungPhat() {
  st.phat = false; $("#phat").textContent = "▶"; cancelAnimationFrame(rafId); henAnhGoc(); ve();
}

// ------------------------------------------------------------------ ve canvas
const cv = $("#cv"), ctx = cv.getContext("2d");
function kichThuoc() {
  const r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  cv.width = Math.round(r.width * dpr); cv.height = Math.round(r.height * dpr);
  veVo();
  ve();
}
function heSo() {
  const r = cv.getBoundingClientRect();
  const s0 = Math.min(r.width / W, r.height / H);
  const s = s0 * st.zoom;
  const bx = (r.width - W * s0) / 2, by = (r.height - H * s0) / 2;
  return {s, bx, by, w: r.width, h: r.height};
}
function raAnh(cx, cy) { const {s, bx, by} = heSo(); return [(cx - bx) / s + st.ox, (cy - by) / s + st.oy]; }
function gioiHan() {
  const {s, w, h, bx, by} = heSo();
  const vw = (w - 2 * bx) / s, vh = (h - 2 * by) / s;
  st.ox = Math.min(Math.max(st.ox, 0), Math.max(0, W - vw));
  st.oy = Math.min(Math.max(st.oy, 0), Math.max(0, H - vh));
}
let henVe = false;
function ve() {
  if (henVe) return;
  henVe = true;
  requestAnimationFrame(() => { henVe = false; veNgay(); });
}
function veNgay() {
  const dpr = window.devicePixelRatio || 1;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = "#15181c"; ctx.fillRect(0, 0, cv.width, cv.height);
  if (!st.info) return;
  const kh = khungHt();
  if (!kh) return;
  const {s, bx, by} = heSo();
  ctx.setTransform(dpr * s, 0, 0, dpr * s, dpr * (bx - st.ox * s), dpr * (by - st.oy * s));
  const k = `${ten()}/${st.vong}/${kh.o}`;
  const goc = !st.phat && anhGoc.get(k);
  const im = goc || layAnh(st.vong, kh.o);
  ctx.filter = st.tuongPhan ? "contrast(1.6) brightness(1.15)" : "none";
  if (im && im.complete && im.naturalWidth) ctx.drawImage(im, 0, 0, W, H);
  ctx.filter = "none";
  const L = layLop(st.vong, kh.o);
  if (!st.anMau && L.img) {
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(L.img, 0, 0, W, H);
  }
  const px = 1 / s;               // 1 px man hinh
  if (st.goiY && st.info.co_goi_y) {
    ctx.save();
    ctx.setLineDash([8 * px, 6 * px]); ctx.lineWidth = 2 * px; ctx.strokeStyle = "#22d3ee";
    for (const pl of layRanh(st.vong, kh.o)) {
      ctx.beginPath(); pl.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke();
    }
    ctx.restore();
  }
  if (!st.anMau) {
    for (const n of L.nhan) {
      if (n.cheo) {                                  // goi y theo camera kia: vong net dut, chu "~k"
        const r = 13 * px;
        ctx.save();
        ctx.setLineDash([3 * px, 2 * px]); ctx.lineWidth = 2 * px; ctx.strokeStyle = mauSo(n.so);
        ctx.fillStyle = "rgba(0,0,0,.55)";
        ctx.beginPath(); ctx.arc(n.x, n.y, r, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
        ctx.fillStyle = "#fff"; ctx.font = `bold ${12 * px}px system-ui`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(`≈${n.so}`, n.x, n.y + 0.5 * px);
        ctx.restore();
        continue;
      }
      const r = 11 * px;
      ctx.beginPath(); ctx.arc(n.x, n.y, r, 0, 2 * Math.PI);
      ctx.fillStyle = n.so ? mauSo(n.so) : "#888"; ctx.fill();
      ctx.lineWidth = 2 * px; ctx.strokeStyle = "#000"; ctx.stroke();
      ctx.fillStyle = "#000"; ctx.font = `bold ${14 * px}px system-ui`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(hienThi(n.so), n.x, n.y + 0.5 * px);
    }
  }
  // da giac dang ve
  if (st.poly.length) {
    ctx.lineWidth = 2 * px; ctx.strokeStyle = "#39ff14"; ctx.fillStyle = "rgba(57,255,20,.12)";
    ctx.beginPath(); st.poly.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    if (st.chuot && !st.keo) ctx.lineTo(...st.chuot);
    ctx.closePath(); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#39ff14";
    for (const [x, y] of st.poly) { ctx.beginPath(); ctx.arc(x, y, 3 * px, 0, 2 * Math.PI); ctx.fill(); }
  }
  if (st.choChonSo) {
    ctx.lineWidth = 2 * px; ctx.strokeStyle = "#fff"; ctx.setLineDash([6 * px, 4 * px]);
    ctx.beginPath(); st.choChonSo.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath(); ctx.stroke();
    ctx.setLineDash([]);
  }
  // net co dang ve
  if (st.net && st.net.pts.length) {
    ctx.lineCap = ctx.lineJoin = "round";
    ctx.strokeStyle = st.net.loai === "muc" ? "rgba(255,0,255,.55)" : st.net.loai === "xoa_muc" ? "rgba(255,255,255,.4)" : "rgba(255,255,255,.55)";
    ctx.lineWidth = 2 * st.co;
    ctx.beginPath(); st.net.pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    if (st.net.pts.length === 1) ctx.lineTo(st.net.pts[0][0] + 0.01, st.net.pts[0][1]);
    ctx.stroke();
  }
  if ((st.cheDo === "tay" || st.cheDo === "muc") && st.chuot) {
    ctx.lineWidth = 1.5 * px; ctx.strokeStyle = st.cheDo === "muc" ? "#ff00ff" : "#fff";
    ctx.beginPath(); ctx.arc(st.chuot[0], st.chuot[1], st.co, 0, 2 * Math.PI); ctx.stroke();
  }
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  const tt = [`góc ${kh.theta.toFixed(0)}° · vòng ${st.vong}`, laKhungTrain() ? "✓ khung train" : "", goc ? "ảnh gốc" : "",
    st.zoom > 1 ? `×${st.zoom.toFixed(1)}` : "",
    L.v !== st.v && L.v >= 0 ? "đang cập nhật màu…" : ""].filter(Boolean);
  $("#trang-thai-khung").textContent = tt.join(" · ");
  $("#goc").textContent = `${kh.theta.toFixed(0)}°`;
  veVo();
  veKhungNay();
}

// ------------------------------------------------------------------ ban do vo
const cvo = $("#vo"), vctx = cvo.getContext("2d");
function veVo() {
  const r = cvo.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  if (cvo.width !== Math.round(r.width * dpr)) { cvo.width = Math.round(r.width * dpr); cvo.height = Math.round(r.height * dpr); }
  vctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const w = r.width, h = r.height, thanh = 14;
  vctx.fillStyle = "#fff"; vctx.fillRect(0, 0, w, h);
  if (!st.info) return;
  if (voV !== st.v) {
    voV = st.v;
    const tenLq = ten();
    moAnh(`/api/vo/${tenLq}.png?v=${st.v}`).then((i) => { if (ten() === tenLq) { voImg = i; veVo(); } }).catch(() => {});
  }
  const hv = h - thanh;
  if (voImg) {
    vctx.imageSmoothingEnabled = false; vctx.drawImage(voImg, 0, thanh, w, hv);
    const n = st.info.n_hang;
    if (st.info.kia && st.info.kia.co_nhan && voImg.naturalHeight > n) {   // bang duoi = camera kia (da can)
      const y = thanh + hv * (n + 1) / voImg.naturalHeight;
      vctx.fillStyle = "rgba(255,255,255,.8)"; vctx.fillRect(2, y + 1, 92, 12);
      vctx.fillStyle = "#333"; vctx.font = "10px system-ui"; vctx.textBaseline = "top";
      vctx.fillText(`↓ ${st.info.kia.ten} (đã căn)`, 4, y + 2);
    }
  }
  // vung nhin ro quanh goc dang xem (|phi| < phi_ve), mo phan con lai
  const kh = khungHt();
  if (kh) {
    const g = kh.theta, a = st.info.phi_ve;
    vctx.fillStyle = "rgba(0,0,0,.28)";
    const x0 = ((g - a) / 360) * w, x1 = ((g + a) / 360) * w;
    const toi = (u0, u1) => { if (u1 > u0) vctx.fillRect(u0, thanh, u1 - u0, hv); };
    if (x0 >= 0 && x1 <= w) { toi(0, x0); toi(x1, w); } else if (x0 < 0) toi(x1, x0 + w); else toi(x1 - w, x0);
    vctx.fillStyle = "#e03131"; vctx.fillRect((g / 360) * w - 1, 0, 2, h);
  }
  // thuoc goc + dai phu
  vctx.fillStyle = "#f1f3f5"; vctx.fillRect(0, 0, w, thanh);
  const pg = st.thongKe ? st.thongKe.phu_goc : [];
  pg.forEach((p, i) => { if (p > 0) { vctx.fillStyle = `rgba(43,138,62,${0.25 + 0.75 * p})`; vctx.fillRect((i / pg.length) * w, 9, w / pg.length + 0.5, 5); } });
  vctx.fillStyle = "#5f6773"; vctx.font = "10px system-ui"; vctx.textBaseline = "top";
  for (let g = 0; g < 360; g += 30) { const x = (g / 360) * w; vctx.fillRect(x, 0, 1, 4); vctx.fillText(`${g}°`, x + 2, 0); }
  for (const t of dsThaoTac) {
    if (t.goc == null) continue;
    vctx.fillStyle = t.loai === "khoanh" ? (t.so ? mauSo(t.so) : "#888") : "#333";
    vctx.fillRect((t.goc / 360) * w - 1.5, 5, 3, 5);
  }
  const tk = st.thongKe;
  if (tk) {
    const tamGiac = (g, mau, len) => {
      const x = (g / 360) * w;
      vctx.fillStyle = mau; vctx.beginPath();
      if (len) { vctx.moveTo(x - 6, thanh + 9); vctx.lineTo(x + 6, thanh + 9); vctx.lineTo(x, thanh); }
      else { vctx.moveTo(x - 5, h); vctx.lineTo(x + 5, h); vctx.lineTo(x, h - 8); }
      vctx.closePath(); vctx.fill(); vctx.strokeStyle = "#000"; vctx.lineWidth = 1; vctx.stroke();
    };
    for (const g of tk.goc_goi_y || []) tamGiac(g, "#ff922b", false);
    for (const e of tk.khung_train || []) tamGiac(e.theta, e.phu >= st.info.phu_khung ? "#2b8a3e" : "#ffd43b", true);
  }
}
cvo.addEventListener("mousedown", (e) => {
  if (!st.info) return;
  const tua = (ev) => { const r = cvo.getBoundingClientRect(); toiGoc(((ev.clientX - r.left) / r.width) * 360); };
  tua(e);
  const mv = (ev) => tua(ev), up = () => { window.removeEventListener("mousemove", mv); window.removeEventListener("mouseup", up); };
  window.addEventListener("mousemove", mv); window.addEventListener("mouseup", up);
});

// ------------------------------------------------------------------ chuot tren khung
function datCheDo(m) {
  st.cheDo = m;
  $$(".che-do").forEach((b) => b.classList.toggle("dang", b.dataset.cheDo === m));
  cv.className = m;
  if (m !== "khoanh") st.poly = [];
  if (m !== "chon") boChon();
  ve();
}
cv.addEventListener("contextmenu", (e) => e.preventDefault());
cv.addEventListener("mousedown", (e) => {
  if (!st.info || st.choChonSo) return;
  const p = raAnh(e.offsetX, e.offsetY);
  if (e.button === 1 || (e.button === 0 && e.shiftKey)) {       // di chuyen anh
    st.keo = {loai: "pan", x: e.clientX, y: e.clientY, ox: st.ox, oy: st.oy};
    cv.classList.add("keo"); e.preventDefault(); return;
  }
  if (st.phat) dungPhat();
  if (st.cheDo === "khoanh") {
    if (e.button === 2) { st.poly.pop(); ve(); return; }
    if (e.button === 0) st.keo = {loai: "khoanh", x: e.clientX, y: e.clientY, tuDo: false, moi: st.poly.length === 0, p};
  } else if (st.cheDo === "chon" && e.button === 0) {
    chonTai(p);
  } else if (st.cheDo === "tay" && e.button === 0) {
    st.net = {loai: "tay", pts: [p]}; st.keo = {loai: "net"}; ve();
  } else if (st.cheDo === "muc" && (e.button === 0 || e.button === 2)) {
    st.net = {loai: e.button === 0 ? "muc" : "xoa_muc", pts: [p]}; st.keo = {loai: "net"}; ve();
  }
});
window.addEventListener("mousemove", (e) => {
  if (!st.info) return;
  const r = cv.getBoundingClientRect();
  const p = raAnh(e.clientX - r.left, e.clientY - r.top);
  st.chuot = p;
  const k = st.keo;
  if (k && k.loai === "pan") {
    const {s} = heSo();
    st.ox = k.ox - (e.clientX - k.x) / s; st.oy = k.oy - (e.clientY - k.y) / s; gioiHan();
  } else if (k && k.loai === "khoanh") {
    if (!k.tuDo && Math.hypot(e.clientX - k.x, e.clientY - k.y) > 5) { k.tuDo = true; st.poly.push(k.p); }
    if (k.tuDo) {
      const q = st.poly[st.poly.length - 1], {s} = heSo();
      if (Math.hypot(p[0] - q[0], p[1] - q[1]) * s >= 4) st.poly.push(p);
    }
  } else if (k && k.loai === "net") {
    const q = st.net.pts[st.net.pts.length - 1];
    if (Math.hypot(p[0] - q[0], p[1] - q[1]) >= Math.max(1.5, st.co / 3)) st.net.pts.push(p);
  }
  if (e.target === cv || k) ve();
});
window.addEventListener("mouseup", (e) => {
  const k = st.keo;
  st.keo = null;
  cv.classList.remove("keo");
  if (!k) return;
  if (k.loai === "khoanh") {
    if (k.tuDo) { if (k.moi) khepDaGiac(e); }      // ve tu do tu dau -> tha chuot la khep
    else st.poly.push(k.p);
    ve();
  } else if (k.loai === "net" && st.net) {
    const net = st.net;
    st.net = null;
    guiThaoTac({loai: net.loai, pts: net.pts, r: st.co});
  }
});
cv.addEventListener("dblclick", (e) => {
  if (st.cheDo !== "khoanh") return;
  // 2 click cua double-click da them 2 diem trung nhau -> bo 1
  if (st.poly.length >= 2) {
    const a = st.poly[st.poly.length - 1], b = st.poly[st.poly.length - 2], {s} = heSo();
    if (Math.hypot(a[0] - b[0], a[1] - b[1]) * s < 6) st.poly.pop();
  }
  khepDaGiac(e);
});
cv.addEventListener("wheel", (e) => {
  if (!st.info) return;
  e.preventDefault();
  const p = raAnh(e.offsetX, e.offsetY);
  st.zoom = Math.min(8, Math.max(1, st.zoom * (e.deltaY < 0 ? 1.25 : 0.8)));
  const {s, bx, by} = heSo();
  st.ox = p[0] - (e.offsetX - bx) / s; st.oy = p[1] - (e.offsetY - by) / s;
  gioiHan(); ve();
}, {passive: false});
cv.addEventListener("mouseleave", () => { st.chuot = null; ve(); });

// ------------------------------------------------------------------ khoanh -> chon so
function khepDaGiac(e) {
  if (st.poly.length < 3) { if (st.poly.length) bao("Đa giác cần ít nhất 3 điểm."); return; }
  const poly = st.poly;
  st.poly = [];
  if (st.soChon !== null) {                                // so gan san: chi dung cho DUNG 1 da giac nay
    const so = st.soChon;
    datSoChon(null);
    guiThaoTac({loai: "khoanh", pts: poly, so, de: st.de});
    return;
  }
  moChonSo(poly, e);
}
function moChonSo(poly, e) {
  st.choChonSo = poly;
  const gt = st.info.gt || 5;
  const coSan = (st.thongKe ? st.thongKe.hoc.map((h) => h.so) : []);
  const n = Math.min(9, Math.max(gt, ...coSan, 1));
  const ns = $("#nut-so");
  ns.innerHTML = "";
  for (let so = 1; so <= n; so++) {
    const b = document.createElement("button");
    b.textContent = so;
    b.style.borderColor = mauSo(so); b.style.background = mauSo(so) + "";
    b.style.background = `rgba(${st.info.mau[so - 1].join(",")},.35)`;
    b.title = coSan.includes(so) ? "nối thêm vào hộc đã có" : "hộc mới";
    b.onclick = () => chotSo(so);
    ns.appendChild(b);
  }
  if (n < 9) {
    const b = document.createElement("button");
    b.textContent = "+"; b.title = `hộc số ${n + 1}`;
    b.onclick = () => chotSo(n + 1);
    ns.appendChild(b);
  }
  $("#de-pop").checked = st.de;
  st.goiYSo = null;
  $("#goi-y-so").textContent = "";
  const kh = khungHt();
  api("/api/goi_y_so", {vong: st.vong, o: kh.o, pts: poly}).then((g) => {
    if (st.choChonSo !== poly || !g.so) return;
    st.goiYSo = g.so;
    const b = [...ns.children].find((x) => +x.textContent === g.so);
    if (b) b.classList.add("goi-y");
    $("#goi-y-so").innerHTML = `Gợi ý: <b>hộc ${g.so}</b> (theo ${g.nguon}, ${Math.round(100 * g.ti_le)}%) · Enter để chọn`;
  }).catch(() => {});
  const box = $("#o-chon-so"), wr = $("#khung-wrap").getBoundingClientRect();
  box.hidden = false;
  const x = (e && e.clientX ? e.clientX : wr.left + wr.width / 2) - wr.left, y = (e && e.clientY ? e.clientY : wr.top + wr.height / 2) - wr.top;
  box.style.left = `${Math.min(Math.max(8, x + 12), wr.width - box.offsetWidth - 8)}px`;
  box.style.top = `${Math.min(Math.max(8, y + 12), wr.height - box.offsetHeight - 8)}px`;
  ve();
}
function dongChonSo() { st.choChonSo = null; $("#o-chon-so").hidden = true; ve(); }
function chotSo(so) {
  const poly = st.choChonSo;
  const de = $("#de-pop").checked;
  dongChonSo();
  if (poly) guiThaoTac({loai: "khoanh", pts: poly, so, de});
}
$("#o-chon-so .so-0").onclick = () => chotSo(0);
$("#huy-pop").onclick = () => { const p = st.choChonSo; dongChonSo(); if (p) { st.poly = p; ve(); } };

async function guiThaoTac(body) {
  const kh = khungHt();
  try {
    const j = await api("/api/thao_tac", {...body, vong: st.vong, o: kh.o});
    nhanPhienBan(j);
    if (body.loai === "khoanh") bao(body.so ? `Đã gán hộc ${body.so}${body.de ? " (đè)" : ""}` : "Đã đánh dấu vùng không chắc");
  } catch (e) {
    bao("Lỗi: " + e.message, true);
    if (body.loai === "khoanh") { st.poly = body.pts; ve(); }
  }
}
function nhanPhienBan(j) {
  st.v = j.v; st.thongKe = j.thong_ke;
  if (j.kia && st.info) st.info.kia = j.kia;
  veBenPhai(); taiThaoTac(); ve();
}

// ------------------------------------------------------------------ chon hoc
async function chonTai(p) {
  const kh = khungHt();
  try {
    const j = await api(`/api/tai/${st.vong}/${kh.o}?x=${p[0]}&y=${p[1]}`);
    if (j.so && j.so >= 1 && j.so <= 9) chonHoc(j.so);
    else if (j.so === 255) bao("Vùng không chắc.");
    else { boChon(); bao("Chỗ này chưa gán hộc."); }
  } catch (e) { bao(e.message, true); }
}
function chonHoc(so) {
  st.chon = so;
  if (st.cheDo !== "chon") { st.cheDo = "chon"; $$(".che-do").forEach((b) => b.classList.toggle("dang", b.dataset.cheDo === "chon")); cv.className = "chon"; }
  $("#hoc-chon").hidden = false;
  const h = st.thongKe.hoc.find((x) => x.so === so);
  const laLep = (st.thongKe.hoc_lep || []).includes(so);
  $("#hoc-chon-ten").innerHTML = `<span style="color:${mauSo(so)}">■</span> Hộc ${so}${laLep ? ` <span class="tag-lep">lép</span>` : ""}` +
    `${h ? ` · ${h.do}° · ${h.lan} lần khoanh` : ""}`;
  $("#lep-hoc").textContent = laLep ? "Bỏ đánh dấu lép" : "Hộc lép (không có múi)";
  $("#lep-hoc").classList.toggle("dang", laLep);
  const ds = $("#doi-so");
  ds.innerHTML = "";
  for (let k = 1; k <= 9; k++) {
    if (k === so) continue;
    const b = document.createElement("button");
    b.textContent = k; b.style.borderColor = mauSo(k);
    b.onclick = () => doiSo(so, k);
    ds.appendChild(b);
  }
  veBenPhai(); ve();
}
function boChon() { st.chon = null; $("#hoc-chon").hidden = true; veBenPhai(); ve(); }
async function doiSo(tu, sang) {
  try {
    const j = await api("/api/doi_so", {tu, sang});
    nhanPhienBan(j);
    if (sang >= 1 && sang <= 9) chonHoc(sang); else boChon();
  } catch (e) { bao(e.message, true); }
}
$("#xoa-hoc").onclick = async () => {
  if (!st.chon) return;
  if (await hoi(`Xóa toàn bộ hộc ${st.chon} trên vỏ quả? (Hoàn tác được)`, [["Xóa", true, "nguy"], ["Thôi", false]])) doiSo(st.chon, 0);
};
$("#bo-chon").onclick = boChon;
$("#lep-hoc").onclick = async () => {               // hoc lep: van khoanh (nhin thay tren vo) nhung GT chi dem hoc co mui
  const so = st.chon;
  if (!so) return;
  const lep = !(st.thongKe.hoc_lep || []).includes(so);
  try {
    nhanPhienBan(await api("/api/lep", {so, lep}));
    chonHoc(so);
    bao(lep ? `Hộc ${so} = hộc lép (không tính vào GT)` : `Hộc ${so}: bỏ đánh dấu lép`);
  } catch (e) { bao(e.message, true); }
};

// ------------------------------------------------------------------ ben phai
function veBenPhai() {
  const tk = st.thongKe;
  if (!tk || !st.info) return;
  const gt = st.info.gt;
  const lep = tk.hoc_lep || [], coMui = tk.co_mui_train ?? tk.hoc_train.length, nLep = tk.hoc_train.length - coMui;
  $("#hoc-gt").textContent = `· khung train thấy ${tk.hoc_train.length}${nLep ? ` (${nLep} lép → ${coMui} có múi)` : ""}${gt ? ` / GT ${gt}` : ""}`;
  $("#hoc-gt").title = "GT chỉ đếm hộc có múi; hộc lép vẫn khoanh nhưng đánh dấu «Hộc lép»";
  const kia = st.info.kia || {};
  const kt = $("#kia-tt");
  if (kia.co_nhan) {
    const kp = kia.khop == null ? "chưa có chỗ trùng để so" : `khớp <b style="color:${kia.khop >= 0.65 ? "var(--xanh)" : "var(--nguy)"}">${Math.round(100 * kia.khop)}%</b>`;
    const lech = (kia.lech || []).map(([so, sk]) => `hộc ${so} ở đây = hộc ${sk} bên kia?`);
    kt.innerHTML = `So với ${kia.ten} (hộc ${kia.hoc.join(", ")}): ${kp}` + (lech.length ? ` · <span style="color:var(--nguy)">${lech.join(", ")}</span>` : "") +
      (kia.nguon && !["den", "goc"].includes(kia.nguon) ? ` · <i>căn góc không chắc</i>` : "");
  } else kt.textContent = kia.ly_do ? `Gợi ý từ camera kia: ${kia.ly_do}` : "";
  $("#hoc-gt").style.color = gt && coMui === gt ? "var(--xanh)" : "";
  $("#thanh-phu").style.width = `${100 * tk.phu}%`;
  $("#thanh-phu").style.background = tk.phu >= 0.95 ? "var(--xanh)" : "#e67700";
  $("#phu-chu").textContent = `phủ ${Math.round(100 * tk.phu)}%`;
  const ul = $("#ds-hoc");
  ul.innerHTML = "";
  const n = Math.min(9, Math.max(gt || 0, ...tk.hoc.map((h) => h.so), 1));
  for (let so = 1; so <= n; so++) {
    const h = tk.hoc.find((x) => x.so === so);
    const li = document.createElement("li");
    if (!h) li.classList.add("thieu");
    if (st.chon === so) li.classList.add("dang");
    const trongTrain = tk.hoc_train.includes(so);
    const laLep = lep.includes(so), kiaLep = !laLep && (kia.hoc_lep || []).includes(so);
    li.innerHTML = `<span class="o-mau${laLep ? " lep" : ""}" style="background-color:${mauSo(so)}"></span>Hộc ${so}${trongTrain ? " ✓" : ""}` +
      (laLep ? ` <span class="tag-lep" title="hộc lép, không có múi: không tính vào GT">lép</span>` : "") +
      (kiaLep ? ` <span class="tag-lep goi-y" title="${kia.ten} đánh dấu hộc ${so} là lép">lép?</span>` : "") +
      `<span class="so-lieu">${h ? `${h.do}° · ${h.lan} lần` : "chưa có"}</span>`;
    li.title = trongTrain ? "có trong khung train" : "chưa có trong khung train nào";
    li.onclick = () => {
      if (h) return chonHoc(so);
      datSoChon(so);
      bao(st.soChon === so ? `Vùng khoanh tới sẽ là hộc ${so}` : "Đã bỏ số gán sẵn");
    };
    ul.appendChild(li);
  }
  if (tk.khong_chac > 0) {
    const li = document.createElement("li");
    li.innerHTML = `<span class="o-mau so-0"></span>Không chắc<span class="so-lieu">${Math.round(100 * tk.khong_chac)}% vỏ</span>`;
    ul.appendChild(li);
  }
  $("#hoan-tac").disabled = !tk.so_thao_tac;
  $("#lam-lai").disabled = !tk.lam_lai;
  veTrain();
}

// ------------------------------------------------------------------ khung train
function laKhungTrain() {
  const kh = khungHt();
  return !!(kh && st.thongKe && st.thongKe.khung_train.some((e) => e.vi === kh.fi));
}
function veKhungNay() {
  if (!st.info) return;
  const kh = khungHt();
  const L = kh && lop.get(`${st.vong}/${kh.o}`);
  const r = L && L.rieng && L.v === st.v ? L.rieng : null;
  const la = laKhungTrain();
  const can = Math.round(100 * st.info.phu_khung);
  $("#khung-nay").innerHTML = !kh ? "" : r
    ? `Khung ${kh.theta.toFixed(0)}° v${st.vong}: đã khoanh <b style="color:${r.phu * 100 >= can ? "var(--xanh)" : "#e67700"}">` +
      `${Math.round(100 * r.phu)}%</b> phần quả (cần ≥ ${can}%) · hộc ${r.hoc.join(", ") || "–"}`
    : `Khung ${kh.theta.toFixed(0)}° v${st.vong}: …`;
  const b = $("#nut-train");
  b.classList.toggle("da", la);
  b.textContent = la ? "✓ Là khung train (bấm để bỏ)" : "✓ Đánh dấu khung train";
}
function veTrain() {
  const tk = st.thongKe;
  if (!tk || !st.info) return;
  const kt = tk.khung_train;
  $("#train-dem").textContent = `· ${kt.length}/${st.info.goc_train.length}`;
  const gy = $("#goi-y-goc");
  gy.innerHTML = "";
  if (tk.goc_goi_y.length) {
    gy.append("Còn thiếu góc:");
    for (const g of tk.goc_goi_y) {
      const b = document.createElement("button");
      b.textContent = `${g}°`; b.title = `Tới góc ${g}° (vòng 1)`;
      b.onclick = () => toiGoc(g, 1);
      gy.appendChild(b);
    }
  } else if (kt.length) gy.append("Đủ góc train ✓");
  const ul = $("#ds-train");
  ul.innerHTML = "";
  const kh = khungHt();
  for (const e of kt) {
    const li = document.createElement("li");
    if (kh && e.vi === kh.fi) li.classList.add("dang");
    const du = e.phu >= st.info.phu_khung;
    li.innerHTML = `<span class="mo-ta">${Math.round(e.theta)}° v${e.vong} · <span class="${du ? "" : "thieu"}">` +
      `${Math.round(100 * e.phu)}%</span> · hộc ${e.hoc.join(", ") || "–"}</span>`;
    const b = document.createElement("button"); b.textContent = "↪"; b.title = "Tới khung này";
    b.onclick = () => toiGoc(e.theta, e.vong);
    const x = document.createElement("button"); x.textContent = "✕"; x.title = "Bỏ đánh dấu khung train";
    x.onclick = () => datKhungTrain(e.vi, false);
    li.append(b, x);
    ul.appendChild(li);
  }
  veKhungNay();
}
async function datKhungTrain(fi, bat) {
  // fi: chi so frame video; tim (vong, o) tuong ung
  let vong = null, o = null;
  for (const v of [1, 2]) for (const k of st.khung[v] || []) if (k.fi === fi) { vong = v; o = k.o; }
  if (vong === null) return;
  try {
    let j = await api("/api/khung_train", {vong, o, bat});
    if (j.can_xac_nhan) {
      const ok = await hoi("Khung này chưa khoanh đủ:\n• " + j.ly_do.join("\n• ") +
        "\n\nPhần chưa khoanh sẽ thành 'bỏ qua' khi train. Vẫn đánh dấu?", [["Vẫn đánh dấu", true, "chinh"], ["Khoanh tiếp", false]]);
      if (!ok) return;
      j = await api("/api/khung_train", {vong, o, bat, xac_nhan: true});
    }
    nhanPhienBan(j);
    bao(bat ? "Đã đánh dấu khung train." : "Đã bỏ đánh dấu khung train.");
  } catch (e) { bao(e.message, true); }
}
function doiKhungTrain() {
  const kh = khungHt();
  if (!kh || !st.info) return;
  if (st.phat) dungPhat();
  datKhungTrain(kh.fi, !laKhungTrain());
}
$("#nut-train").onclick = doiKhungTrain;
let dsThaoTac = [];
async function taiThaoTac() {
  try { dsThaoTac = await api("/api/thao_tac"); } catch (e) { dsThaoTac = []; }
  const ul = $("#ds-thao-tac");
  ul.innerHTML = "";
  const ten_ = {khoanh: "Khoanh", tay: "Tẩy", muc: "Mực", xoa_muc: "Xóa mực", doi_so: "Đổi số"};
  for (const t of [...dsThaoTac].reverse()) {
    const li = document.createElement("li");
    let mt = ten_[t.loai] || t.loai;
    if (t.loai === "khoanh") mt = `<span style="color:${t.so ? mauSo(t.so) : "#888"}">■</span> ${t.so ? "Hộc " + t.so : "Không chắc"}${t.de ? " (đè)" : ""}`;
    if (t.loai === "doi_so") mt = `Đổi hộc ${t.tu} → ${t.sang === 0 ? "xóa" : t.sang === 255 ? "không chắc" : t.sang}`;
    if (t.loai === "lep") mt = `<span style="color:${mauSo(t.so)}">■</span> Hộc ${t.so}: ${t.lep ? "lép" : "bỏ lép"}`;
    const noi = t.goc != null ? ` · ${Math.round(t.goc)}° v${t.vong}` : "";
    li.innerHTML = `<span class="mo-ta">${mt}<small style="color:var(--mo)">${noi}</small></span>`;
    if (t.goc != null) {
      const b = document.createElement("button"); b.textContent = "↪"; b.title = "Tới khung đã vẽ";
      b.onclick = () => toiGoc(t.goc, t.vong || 1);
      li.appendChild(b);
    }
    const x = document.createElement("button"); x.textContent = "✕"; x.title = "Bỏ thao tác này";
    x.onclick = async () => { try { nhanPhienBan(await api("/api/bo", {id: t.id})); } catch (e) { bao(e.message, true); } };
    li.appendChild(x);
    ul.appendChild(li);
  }
  veVo();
}

// ------------------------------------------------------------------ ket thuc lan quet
async function ketThuc(kq) {
  if (!st.info) return;
  const dot = $("#chon-dot").value || null;
  let body = {kq, dot};
  if (kq === "loai") {
    const r = await hoi("Loại lần quét này khỏi dữ liệu train?\nGhi lý do (treo ngang, nứt, mốc nặng…):",
      [["Loại", true, "nguy"], ["Thôi", false]], "lý do");
    if (!r || !r.nut) return;
    body.ly_do = r.chu;
  }
  try {
    let j = await api("/api/ket_thuc", body);
    if (j.can_xac_nhan) {
      const ok = await hoi("Chưa đủ:\n• " + j.ly_do.join("\n• ") + "\n\nVẫn đánh dấu xong?", [["Vẫn xong", true, "chinh"], ["Làm tiếp", false]]);
      if (!ok) return;
      j = await api("/api/ket_thuc", {...body, xac_nhan: true});
    }
    bao(kq === "xong" ? "Đã xong lần quét." : kq === "loai" ? "Đã loại lần quét." : "Để sau.");
    await taiDanhSach();
    if (j.ke_tiep) moLanQuet(j.ke_tiep);
    else bao("Hết lần quét trong đợt này 🎉", false, 6000);
  } catch (e) { bao(e.message, true); }
}
$("#xong").onclick = () => ketThuc("xong");
$("#de-sau").onclick = () => ketThuc("de_sau");
$("#loai").onclick = () => ketThuc("loai");

// ------------------------------------------------------------------ cong cu
function datSoChon(so) {           // gan san so cho vung khoanh KE TIEP (1 lan). Bam lai cung so / Esc / click = bo
  st.soChon = so === null || st.soChon === so ? null : so;
  const el = $("#so-chon");
  el.hidden = st.soChon === null;
  el.innerHTML = st.soChon === null ? "" :
    `Vùng khoanh tới: <span class="o-mau" style="background:${st.soChon ? mauSo(st.soChon) : "#999"}"></span>` +
    `<b>${st.soChon ? "hộc " + st.soChon : "không chắc"}</b> ✕`;
}
$("#so-chon").onclick = () => datSoChon(null);
function batTat(id, khoa) {
  st[khoa] = !st[khoa];
  $(id).classList.toggle("dang", st[khoa]);
  ve();
}
$$(".che-do").forEach((b) => (b.onclick = () => datCheDo(b.dataset.cheDo)));
$("#de").onchange = (e) => (st.de = e.target.checked);
$("#co").oninput = (e) => { st.co = +e.target.value; ve(); };
$("#tuong-phan").onclick = () => batTat("#tuong-phan", "tuongPhan");
$("#an-mau").onclick = () => batTat("#an-mau", "anMau");
$("#goi-y").onclick = () => batTat("#goi-y", "goiY");
$("#hoan-tac").onclick = async () => { try { nhanPhienBan(await api("/api/hoan_tac", {})); } catch (e) { bao(e.message, true); } };
$("#lam-lai").onclick = async () => { try { nhanPhienBan(await api("/api/lam_lai", {})); } catch (e) { bao(e.message, true); } };
$("#phim-tat").onclick = () => ($("#phim-hop").hidden = false);
$("#dong-phim").onclick = () => ($("#phim-hop").hidden = true);
$("#phat").onclick = () => (st.phat ? dungPhat() : batPhat());
$("#lui").onclick = () => toiKhung(st.idx - 1);
$("#toi").onclick = () => toiKhung(st.idx + 1);
$("#lui10").onclick = () => toiKhung(st.idx - 5);
$("#toi10").onclick = () => toiKhung(st.idx + 5);
$("#tua").oninput = (e) => { if (st.phat) dungPhat(); toiKhung(+e.target.value); };
$$(".vong").forEach((b) => (b.onclick = () => toiGoc(khungHt() ? khungHt().theta : 0, +b.dataset.vong)));
$("#toi-trong").onclick = toiGocTrain;
$("#chon-dot").onchange = taiDanhSach;
function toiGocTrain() {
  // goc train goi y con thieu, gan nhat theo chieu tang tu goc dang xem
  const gy = (st.thongKe && st.thongKe.goc_goi_y) || [];
  if (!gy.length) { bao(`Đã đủ ${st.info.goc_train.length} góc train. Xem lại các khung train rồi bấm Xong.`); return; }
  const g0 = khungHt() ? khungHt().theta : 0;
  const g = [...gy].sort((a, b) => ((a - g0 + 360 + 1) % 360) - ((b - g0 + 360 + 1) % 360))[0];
  toiGoc(g, 1);
}
function toiChoTrong() {
  const pg = st.thongKe && st.thongKe.phu_goc;
  if (!pg) return;
  const n = pg.length;
  let best = -1, len = 0, bl = 0, bs = 0, start = 0;
  for (let i = 0; i < 2 * n; i++) {
    if (pg[i % n] < 0.5) { if (len === 0) start = i; len++; if (len > bl) { bl = len; bs = start; } } else len = 0;
  }
  if (!bl) { bao("Đã phủ hết vỏ."); return; }
  best = ((bs + Math.min(bl, n) / 2) % n) * (360 / n);
  toiGoc(best);
}

window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" && e.target.type !== "range" && e.target.type !== "checkbox") return;
  if (!$("#hop").hidden) { if (e.key === "Escape") $("#hop-nut").lastChild.click(); return; }
  if (!$("#phim-hop").hidden) { if (e.key === "Escape") $("#phim-hop").hidden = true; return; }
  const k = e.key;
  if (e.repeat && /^[0-9dD]$/.test(k)) { e.preventDefault(); return; }   // giu phim lau: khong lap (tranh so lot ra ngoai o chon so)
  if (st.choChonSo) {                                       // dang hoi so hoc
    if (/^[0-9]$/.test(k)) { chotSo(+k); e.preventDefault(); }
    else if (k === "Enter" && st.goiYSo) { chotSo(st.goiYSo); e.preventDefault(); }
    else if (k === "Escape") $("#huy-pop").click();
    else if (k === "d" || k === "D") $("#de-pop").checked = !$("#de-pop").checked;
    return;
  }
  if (!st.info) return;
  if ((e.ctrlKey || e.metaKey) && (k === "z" || k === "Z")) { $("#hoan-tac").click(); e.preventDefault(); return; }
  if ((e.ctrlKey || e.metaKey) && (k === "y" || k === "Y")) { $("#lam-lai").click(); e.preventDefault(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  switch (k) {
    case " ": st.phat ? dungPhat() : batPhat(); break;
    case "ArrowLeft": toiKhung(st.idx - (e.shiftKey ? 5 : 1)); break;
    case "ArrowRight": toiKhung(st.idx + (e.shiftKey ? 5 : 1)); break;
    case "v": case "V": $$(".vong").find((b) => +b.dataset.vong !== st.vong && !b.disabled)?.click(); break;
    case "f": case "F": toiGocTrain(); break;
    case "t": case "T": doiKhungTrain(); break;
    case "k": case "K": datCheDo("khoanh"); break;
    case "l": case "L": datCheDo("chon"); break;
    case "e": case "E": datCheDo("tay"); break;
    case "m": case "M": datCheDo("muc"); break;
    case "Enter": case "n": case "N": khepDaGiac(null); break;
    case "Backspace": st.poly.pop(); ve(); break;
    case "Escape": if (st.poly.length) { st.poly = []; ve(); } else if (st.soChon !== null) datSoChon(null); else boChon(); break;
    case "d": case "D": $("#de").checked = st.de = !st.de; break;
    case "[": st.co = Math.max(3, Math.round(st.co * 0.8)); $("#co").value = st.co; ve(); break;
    case "]": st.co = Math.min(60, Math.round(st.co * 1.25)); $("#co").value = st.co; ve(); break;
    case "u": case "U": $("#hoan-tac").click(); break;
    case "c": case "C": $("#tuong-phan").click(); break;
    case "h": case "H": $("#an-mau").click(); break;
    case "g": case "G": if (!$("#goi-y").disabled) $("#goi-y").click(); break;
    default:
      if (/^[0-9]$/.test(k)) datSoChon(+k);
      else return;
  }
  e.preventDefault();
});
window.addEventListener("beforeunload", (e) => { if (st.poly.length || st.choChonSo) { e.preventDefault(); e.returnValue = ""; } });

// ------------------------------------------------------------------ tab xuat
$$(".tab").forEach((b) => (b.onclick = () => {
  $$(".tab").forEach((x) => x.classList.toggle("dang", x === b));
  $("#tab-gan").hidden = b.dataset.tab !== "gan";
  $("#tab-xuat").hidden = b.dataset.tab !== "xuat";
  if (b.dataset.tab === "gan") kichThuoc(); else theoDoiXuat();
}));
$("#nut-xuat").onclick = async () => {
  try { await api("/api/xuat", {}); theoDoiXuat(); } catch (e) { bao(e.message, true); }
};
$("#mo-thu-muc").onclick = () => api("/api/xuat/mo_thu_muc", {}).catch((e) => bao(e.message, true));
async function theoDoiXuat() {
  const t = await api("/api/xuat/trang_thai");
  $("#xuat-log").textContent = t.log.join("\n");
  $("#xuat-log").scrollTop = 1e9;
  $("#nut-xuat").disabled = t.dang_chay;
  $("#nut-xuat").textContent = t.dang_chay ? "Đang xuất…" : "⇩ Xuất dữ liệu train";
  const kq = $("#xuat-kq");
  if (t.loi) kq.innerHTML = `<p style="color:var(--nguy)"><b>Lỗi:</b> ${t.loi}</p>`;
  else if (t.kq) {
    const r = t.kq;
    kq.innerHTML = `<table>
      <tr><td>Khung</td><td><b>${r.so_khung}</b></td></tr>
      <tr><td>Lần quét / quả</td><td>${r.so_lan_quet} / ${r.so_qua}</td></tr>
      <tr><td>Tỉ lệ pixel ranh / bỏ qua</td><td>${(100 * r.ti_le_ranh).toFixed(1)}% / ${(100 * r.ti_le_bo).toFixed(1)}%</td></tr>
      <tr><td>Gói zip</td><td><code>${r.zip}</code> (${r.zip_mb.toFixed(0)} MB)</td></tr></table>`;
    $("#xuat-xem").hidden = false;
    $("#xuat-xem").src = `/api/xuat/xem.jpg?t=${Date.now()}`;
  } else kq.innerHTML = "";
  if (t.dang_chay) setTimeout(theoDoiXuat, 1000);
}

// ------------------------------------------------------------------ khoi dong
new ResizeObserver(kichThuoc).observe($("#khung-wrap"));
new ResizeObserver(() => veVo()).observe($("#vo-wrap"));
datCheDo("khoanh");
(async () => {
  try { await taiDanhSach(); } catch (e) { bao("Không đọc được hàng đợi: " + e.message, true, 8000); }
  try { nhanThongTin(await api("/api/lan_quet")); } catch (e) { /* chua mo lan quet nao */ }
})();
