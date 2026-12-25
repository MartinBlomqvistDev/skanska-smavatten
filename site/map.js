"use strict";

const SKANE = [[55.33, 12.44], [56.53, 14.6]];
const NEARBY_KM = 3;
const MAX_MATCHES = 7;
const CITY_SIZE = 30; // the label size of the largest towns, which need no neighbour to be recognised

const css = getComputedStyle(document.documentElement);
const colour = (name) => css.getPropertyValue(name).trim();
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const byId = (id) => document.getElementById(id);

const map = L.map("map", {
  minZoom: 7,
  maxBounds: L.latLngBounds(SKANE).pad(0.4),
  zoomControl: false,
  zoomSnap: 0.5,
  zoomAnimation: !still,
  fadeAnimation: !still,
});
map.attributionControl.setPrefix(false);
L.control.zoom({ position: "bottomright", zoomInTitle: "Zooma in", zoomOutTitle: "Zooma ut" }).addTo(map);
L.control.scale({ imperial: false, position: "bottomleft" }).addTo(map);
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 19,
  attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMaps bidragsgivare</a>, © Lantmäteriet',
}).addTo(map);

/* The map's height follows the text around it, which changes when the font loads and when a search answers. */
new ResizeObserver(() => map.invalidateSize({ pan: false })).observe(map.getContainer());

/* Leaflet focuses the map on a click. The focus frame is for the keyboard only. */
const frame = map.getContainer();
frame.addEventListener("pointerdown", () => frame.classList.add("by-pointer"), { capture: true });
frame.addEventListener("keydown", () => frame.classList.remove("by-pointer"));

/* The address keeps the view, so that a link can point at one village: #zoom/latitude/longitude. */
function viewFromAddress() {
  const [zoom, lat, lon] = location.hash.slice(1).split("/").map(Number);
  if ([zoom, lat, lon].every(Number.isFinite) && L.latLngBounds(SKANE).pad(0.2).contains([lat, lon])) {
    map.setView([lat, lon], zoom);
    return true;
  }
  return false;
}
if (!viewFromAddress()) map.fitBounds(SKANE);
map.on("moveend", () => {
  const { lat, lng } = map.getCenter();
  history.replaceState(null, "", `#${map.getZoom()}/${lat.toFixed(4)}/${lng.toFixed(4)}`);
});
addEventListener("hashchange", viewFromAddress);

/* The places: filled dots without water on today's map, rings with water. */
const renderer = L.canvas({ padding: 0.3, tolerance: 9 });
const radius = () => Math.max(1.7, Math.min(11, (map.getZoom() - 6) * 0.95));
const style = (wet) =>
  wet
    ? { radius: radius(), color: colour("--wet"), weight: radius() < 4 ? 1.4 : 3, fillColor: "#fff", fillOpacity: 1 }
    : { radius: radius(), color: "#fff", weight: radius() < 4 ? 0 : 1.5, fillColor: colour("--dry"), fillOpacity: 1 };
const dots = [];

function popup(lat, lon, wet) {
  const today = `https://www.google.com/maps/@?api=1&map_action=map&center=${lat},${lon}&zoom=18&basemap=satellite`;
  const water = wet
    ? "Dagens karta visar vatten inom 50 meter."
    : "Dagens karta visar inget vatten inom 50 meter. Det kan ändå finnas kvar.";
  return `<strong>Här låg troligen ett småvatten på 1940-talet</strong><p>${water}</p>
    <a href="${today}" target="_blank" rel="noopener">Se platsen från ovan i dag</a>`;
}

const loaded = fetch("places.json")
  .then((response) => (response.ok ? response.json() : Promise.reject(new Error(response.status))))
  .then((places) => {
    for (const [lon, lat, wet] of places) {
      const dot = L.circleMarker([lat, lon], { renderer, ...style(wet) });
      dot.wet = wet;
      dots.push(dot.bindPopup(() => popup(lat, lon, wet)).addTo(map));
    }
    map.on("zoomend", () => dots.forEach((dot) => dot.setStyle(style(dot.wet)).setRadius(radius())));
  })
  .catch(() => {
    byId("answer").textContent = "Platserna kunde inte hämtas. Prova att ladda om sidan.";
  });

/* The search: names from Topografi 10, fetched when the field is first used. */
const field = byId("place");
const list = byId("matches");
let names = null;
let matches = [];
let chosen = -1;
let label = null;

const plain = (text) => text.toLocaleLowerCase("sv").normalize("NFD").replace(/[\u0300-\u036f]/g, "").trim();

function fetchNames() {
  names ??= fetch("names.json")
    .then((response) => (response.ok ? response.json() : Promise.reject(new Error(response.status))))
    .then((rows) => rows.map(([name, lat, lon, near, size]) => ({ name, lat, lon, near, size, key: plain(name) })))
    .catch(() => {
      names = null;
      return [];
    });
  return names;
}

/* Exact names first, then names that start with the text, then words inside a name. Larger places first. */
function find(rows, text) {
  const key = plain(text);
  const exact = text.toLocaleLowerCase("sv").trim();
  const order = (row) => {
    if (row.name.toLocaleLowerCase("sv") === exact) return 0;
    if (row.key === key) return 1;
    if (row.key.startsWith(key)) return 2;
    return row.key.includes(` ${key}`) ? 3 : 4;
  };
  return rows
    .map((row) => ({ ...row, order: order(row) }))
    .filter((row) => row.order < 4)
    .sort((a, b) => a.order - b.order || b.size - a.size || a.name.localeCompare(b.name, "sv"))
    .slice(0, MAX_MATCHES);
}

function show(rows) {
  matches = rows;
  chosen = rows.length ? 0 : -1;
  list.replaceChildren(
    ...rows.map((row, i) => {
      const item = document.createElement("li");
      item.id = `match-${i}`;
      item.role = "option";
      item.textContent = row.size >= CITY_SIZE ? row.name : `${row.name}, nära ${row.near}`;
      item.addEventListener("pointerdown", (event) => event.preventDefault());
      item.addEventListener("click", () => go(row));
      return item;
    }),
  );
  mark();
}

function mark() {
  list.hidden = matches.length === 0;
  field.setAttribute("aria-expanded", String(matches.length > 0));
  [...list.children].forEach((item, i) => item.setAttribute("aria-selected", String(i === chosen)));
  if (chosen >= 0) field.setAttribute("aria-activedescendant", `match-${chosen}`);
  else field.removeAttribute("aria-activedescendant");
}

async function go({ name, lat, lon }) {
  show([]);
  field.value = name;
  field.blur();
  await loaded;
  const count = dots.filter((dot) => map.distance(dot.getLatLng(), [lat, lon]) <= NEARBY_KM * 1000).length;
  const places = count === 1 ? "1 plats" : `${count || "Inga"} platser`;
  byId("answer").textContent = `${places} inom ${NEARBY_KM} km från ${name}.${count ? "" : " Det kan ändå ha legat småvatten här."}`;
  map.closePopup();
  map.invalidateSize();
  map.fitBounds(L.latLng(lat, lon).toBounds(NEARBY_KM * 2000), { animate: false });
  label?.remove();
  label = L.circle([lat, lon], { radius: NEARBY_KM * 1000, color: "#111", weight: 1.5, dashArray: "4 5", fill: false, interactive: false }).addTo(map);
}

field.addEventListener("focus", fetchNames, { once: true });
field.addEventListener("input", async () => {
  const text = field.value;
  if (plain(text).length < 2) {
    show([]);
    return;
  }
  const rows = await fetchNames();
  if (field.value !== text) return;
  show(find(rows, text));
  byId("answer").textContent = matches.length ? "" : `Hittar ingen plats som heter ${text.trim()}. Prova en by i närheten.`;
});
field.addEventListener("keydown", (event) => {
  if (event.key === "Escape") show([]);
  if ((event.key !== "ArrowDown" && event.key !== "ArrowUp") || !matches.length) return;
  event.preventDefault();
  chosen = (chosen + (event.key === "ArrowDown" ? 1 : -1) + matches.length) % matches.length;
  mark();
});
field.addEventListener("blur", () => show([]));
byId("search").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (plain(field.value).length < 2) return;
  const row = matches[chosen] ?? find(await fetchNames(), field.value)[0];
  if (row) go(row);
});

const about = byId("about");
byId("open-about").addEventListener("click", () => about.showModal());
byId("close-about").addEventListener("click", () => about.close());
about.addEventListener("click", (event) => {
  if (event.target === about) about.close();
});
