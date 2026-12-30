import React, { useState, useRef, useEffect } from "react";
import { createRoot } from "react-dom/client";
import "./app.css";

const clock = (n) =>
  Math.floor(n / 60) + ":" + String(Math.floor(n % 60)).padStart(2, "0");
function App() {
  const [en, language] = useState(false),
    t = (tr, english) => (en ? english : tr);
  const [clip, setClip] = useState(null),
    [mode, setMode] = useState("auto"),
    [method, setMethod] = useState("");
  const uhd = mode === "4k";
  const hd = mode === "auto" && clip?.fullHD;
  const [time, seek] = useState(0),
    [split, divide] = useState(50),
    [frames, show] = useState([]);
  const [busy, work] = useState(""),
    [error, fail] = useState(false),
    [ready, done] = useState(false);
  const [progress, report] = useState(0),
    [drag, highlight] = useState(false);
  const [scenes, setScenes] = useState([]);
  const input = useRef(null);
  const ai = Boolean(clip?.fast);
  const automatic = ai && clip.automatic;
  const scale = clip && Math.min(clip.width, clip.height) <= 540 ? 2 : 1;
  const options = hd
    ? "m=fullhd"
    : automatic
      ? "m=fast&k=4" + (uhd ? "&uhd=1" : "")
      : ai
        ? "m=fast&k=0"
        : "s=" +
          (clip && Math.min(clip.width, clip.height) > 720 ? 15 : 35) +
          "&x=" +
          scale;
  async function post(route, body) {
    const response = await fetch(route, { method: "POST", body });
    if (!response.ok) throw Error();
    return response.json();
  }
  async function load(file) {
    if (!file || busy) return;
    work("load");
    fail(false);
    done(false);
    try {
      const info = await post("upload", file);
      show([]);
      seek(0);
      setMode(info.fullHD ? "auto" : "model");
      setMethod("");
      setScenes([]);
      setClip({ ...info, id: Date.now(), name: file.name });
    } catch {
      fail(true);
    } finally {
      work("");
    }
  }
  useEffect(() => {
    if (!clip) return;
    let active = true;
    const timer = setTimeout(
      async () => {
        const url = "frame?id=" + clip.id + "&t=" + time + "&";
        const pair = [
          url + (hd ? "m=fullhd&original=1" : "s=0&x=1"),
          url + options,
        ].map((src) => {
          const img = new Image();
          img.src = src;
          return img;
        });
        try {
          await Promise.all(pair.map((i) => i.decode()));
          if (active) {
            show(pair.map((i) => i.src));
            fail(false);
          }
        } catch {
          if (active) fail(true);
        }
      },
      ai ? 700 : 240,
    );
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [clip, time, options]);
  async function encode() {
    work("encode");
    fail(false);
    report(0);
    done(false);
    const timer = setInterval(
      () =>
        fetch("progress")
          .then((r) => r.json())
          .then(report)
          .catch(() => {}),
      600,
    );
    try {
      const result = await post("export?" + options);
      setScenes(result.scenes || []);
      setMethod(result.method || "");
      done(true);
    } catch {
      fail(true);
    } finally {
      clearInterval(timer);
      work("");
    }
  }
  const choose = () => input.current.click();
  return (
    <>
      <header>
        <b>
          <i>◩</i> ClarityFrame
        </b>
        <span className="local">
          ● &nbsp;{t("Yerel işlem", "Local processing")}
        </span>
        <button onClick={() => language(!en)}>{en ? "TR" : "EN"}</button>
      </header>
      <main>
        <section
          onDragOver={(e) => {
            e.preventDefault();
            highlight(true);
          }}
          onDragLeave={() => highlight(false)}
          onDrop={(e) => {
            e.preventDefault();
            highlight(false);
            load(e.dataTransfer.files[0]);
          }}
        >
          <div className="row">
            <strong>{clip ? clip.name : t("Önizleme", "Preview")}</strong>
            <button disabled={!!busy} onClick={choose}>
              ＋ {t("Video seç", "Choose video")}
            </button>
          </div>
          <input
            type="file"
            hidden
            ref={input}
            accept="video/*,.mkv"
            onChange={(e) => {
              load(e.target.files[0]);
              e.target.value = "";
            }}
          />
          <div className={"stage " + (drag ? "drag" : "")}>
            {!clip ? (
              <div className="empty">
                <svg
                  viewBox="0 0 240 110"
                  width="220"
                  fill="none"
                  stroke="currentColor"
                >
                  {Array.from({ length: 17 }, (_, i) => (
                    <path
                      key={i}
                      opacity={1 - i * 0.05}
                      d={`M0 88 Q40 ${80 - i * 3} 74 ${43 + i * 3} T140 ${16 + i * 5} Q165 ${-16 + i * 7} 197 ${62 + i * 2} L240 89`}
                    />
                  ))}
                </svg>
                <h2>{t("Videonu buraya bırak", "Drop your video here")}</h2>
                <p>MP4 · MOV · MKV · AVI</p>
                <button className="primary" disabled={!!busy} onClick={choose}>
                  {busy ? "…" : t("Dosya seç", "Browse files")}
                </button>
              </div>
            ) : frames.length ? (
              <>
                <img src={frames[0]} alt="Original" />
                <img
                  style={{ clipPath: "inset(0 0 0 " + split + "%)" }}
                  src={frames[1]}
                  alt="Filtered"
                />
                <em>{t("Önce", "Before")}</em>
                <em>{t("Sonra", "After")}</em>
                <div className="divider" style={{ left: split + "%" }}>
                  <b>↔</b>
                </div>
                <input
                  className="compare"
                  aria-label={t("Karşılaştır", "Compare")}
                  type="range"
                  value={split}
                  onChange={(e) => divide(e.target.value)}
                />
              </>
            ) : (
              "…"
            )}
          </div>
          {clip && (
            <div className="row timeline">
              {clock(time)}
              <input
                type="range"
                aria-label={t("Kare", "Frame")}
                min="0"
                step=".01"
                max={Math.max(0, clip.duration - 0.1)}
                value={time}
                disabled={!!busy}
                onChange={(e) => seek(+e.target.value)}
              />
              {clock(clip.duration)}
            </div>
          )}
          {error && (
            <p role="alert">
              {t(
                "İşlem başarısız. Dosyayı, boş alanı ve FFmpeg kurulumunu kontrol et.",
                "Check the file, free space and FFmpeg installation.",
              )}
            </p>
          )}
        </section>
        <aside>
          <h3>{t("Otomatik iyileştirme", "Automatic enhancement")}</h3>
          <p className="note">
            {hd ? (
              <>
                {t("Otomatik Full HD", "Automatic Full HD")} · {clip.width} ×{" "}
                {clip.height} → {hd.size.join(" × ")}
                <br />
                {(ready ? method === "faithful" : hd.neural)
                  ? t(
                      "Yerel model, komşu kareleri kullanır. Üretilen ayrıntı tekrar modele verilmez.",
                      "The local model uses neighboring frames without recycling generated details.",
                    )
                  : t(
                      "FFmpeg ile tek geçişli büyütme ve hafif netleştirme.",
                      "Single-pass FFmpeg scaling with light sharpening.",
                    )}
                {hd.fit.some((v, i) => v !== hd.size[i]) &&
                  t(
                    " Görüntü kırpılmadan sığdırılır. Kenarlarda boşluk kalabilir.",
                    " Fit without cropping. Black bars may appear.",
                  )}
              </>
            ) : !clip || automatic ? (
              t(
                "Hareket bulanıklığını ve titreşimi azaltmak için komşu kareler hizalanır. Üretilen ayrıntılar kaynaktan farklı olabilir.",
                "Neighboring frames are aligned to reduce motion blur and flicker. Generated details may differ from the source.",
              )
            ) : ai ? (
              t(
                "Sahne modelleri eksik. Yerel büyütme modeli kullanılacak.",
                "Scene models missing. Using the local upscaler.",
              )
            ) : (
              t(
                "Yapay zekâ kullanılamıyor veya kısa kenar 720 pikseli aşıyor. FFmpeg ile temel düzeltme uygulanacak.",
                "AI unavailable or short side above 720 pixels. Using basic FFmpeg correction.",
              )
            )}
          </p>
          {(automatic || hd || clip?.fullHD) && (
            <>
              <small>{t("ÇIKTI ÇÖZÜNÜRLÜĞÜ", "OUTPUT RESOLUTION")}</small>
              <div className="sizes">
                {[
                  ...(clip.fullHD ? [["auto", "Full HD"]] : []),
                  ...(ai
                    ? [
                        [
                          "model",
                          automatic
                            ? clip.fullHD
                              ? t("Sahne AI", "Scene AI")
                              : "1080p"
                            : t("Model", "Model"),
                        ],
                      ]
                    : []),
                  ...(automatic ? [["4k", "4K"]] : []),
                ].map(([id, label]) => (
                  <button
                    key={id}
                    className={mode === id ? "active" : ""}
                    aria-pressed={mode === id}
                    disabled={!!busy}
                    onClick={() => {
                      if (mode === id) return;
                      setMode(id);
                      setMethod("");
                      done(false);
                      show([]);
                      setScenes([]);
                    }}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </>
          )}
          <div className="row meta">
            MP4 · H.264
            <span>
              {clip &&
                (hd
                  ? hd.size.join(" × ")
                  : ai
                    ? (automatic ? clip.sizes8[Number(uhd)] : clip.fast).join(
                        " × ",
                      )
                    : Math.floor((clip.width * scale) / 2) * 2 +
                      " × " +
                      Math.floor((clip.height * scale) / 2) * 2)}
            </span>
          </div>
          {ready && scenes.length > 0 && (
            <details className="selection">
              <summary>
                {t("Sahne raporu", "Scene report")} · {scenes.length}
              </summary>
              {scenes.map((s) => (
                <p key={s.first}>
                  {t("Kare", "Frame")} {s.first + 1} ·{" "}
                  {s.model === "anime" ? "AnimeVideo" : "ClarityFrame"}
                  <br />
                  {t("Gürültü tahmini", "Estimated noise")} {s.noise} ·{" "}
                  {s.texture
                    ? t("Ayrıntı ağı etkin", "Detail network active")
                    : t("Kaynak renkleri", "Source colors")}
                </p>
              ))}
            </details>
          )}
          {ready ? (
            <a className="primary" href="result" download>
              {t("MP4 indir", "Download MP4")} ↓
            </a>
          ) : (
            <button
              className="primary"
              disabled={!clip || !!busy}
              onClick={encode}
            >
              {busy === "encode"
                ? progress + "%"
                : hd
                  ? t("Full HD oluştur", "Create Full HD")
                  : t("Kaliteyi Artır", "Enhance video")}{" "}
              ↗
            </button>
          )}
        </aside>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")).render(<App />);
