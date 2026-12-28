import React, { useState, useRef, useEffect } from "react";
import { createRoot } from "react-dom/client";
import "./app.css";

const clock = (n) =>
  Math.floor(n / 60) + ":" + String(Math.floor(n % 60)).padStart(2, "0");
function App() {
  const [en, language] = useState(false),
    t = (tr, english) => (en ? english : tr);
  const [clip, setClip] = useState(null),
    [strength, level] = useState(60),
    [scale, resize] = useState(1),
    [mode, pick] = useState("basic"),
    [look, setLook] = useState(0),
    [anim, setAnim] = useState(1),
    [version, setVersion] = useState(5),
    [uhd, setUhd] = useState(false),
    [accelerate, setAccelerate] = useState(true);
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
  const ai = mode === "fast";
  const short = clip?.fast && Math.min(...clip.fast);
  const selectable = look === 4 || look === 3 || (look === 2 && version === 8);
  const target =
    look === 2 && version === 9
      ? "1080p"
      : selectable
        ? uhd
          ? "4K"
          : "1080p"
        : !short
          ? "1080p / 4K"
          : short === 2160
            ? "4K"
            : short + "p";
  const options = ai
    ? "m=fast&k=" +
      look +
      (look === 2
        ? "&v=" + version + (version === 8 && uhd ? "&uhd=1" : "")
        : look === 3
          ? "&v=" + anim + (uhd ? "&uhd=1" : "")
          : look === 4 && uhd
            ? "&uhd=1"
            : "")
    : "s=" + strength + "&x=" + scale;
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
      pick(info.fast ? "fast" : "basic");
      setVersion(5);
      setAnim(info.animation2 ? 2 : 1);
      setUhd(false);
      setLook(info.fast && info.detail ? 2 : 0);
      if (!info.fast) {
        const shortSide = Math.min(info.width, info.height);
        resize(shortSide <= 540 ? 2 : 1);
        level(shortSide > 720 ? 15 : 35);
      }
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
        const pair = [url + "s=0&x=1", url + options].map((src) => {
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
      const result = await post(
        "export?" +
          options +
          (ai && look === 2 && version !== 9 && !accelerate ? "&coreml=0" : ""),
      );
      setScenes(result.scenes || []);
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
          <h3>{t("Netleştirme", "Enhancement")}</h3>
          <small>{t("İŞLEM MODU", "MODE")}</small>
          {[
            ["basic", t("Hızlı", "Fast"), "FFmpeg"],
            ["fast", t("Yapay zekâ", "AI"), target],
          ].map(([key, name, note]) => (
            <button
              key={key}
              className={"mode " + (mode === key ? "active" : "")}
              aria-pressed={mode === key}
              disabled={!!busy || (key === "fast" && !clip?.fast)}
              onClick={() => {
                if (mode === key) return;
                pick(key);
                show([]);
                done(false);
              }}
            >
              {name} <span>{note}</span>
            </button>
          ))}
          <div className="mode">
            Ultra <span>{t("Yakında", "Planned")}</span>
          </div>
          {clip && !clip.fast && (
            <p className="note">
              {t(
                "Yapay zekâ modu için kısa kenarı en fazla 720 piksel olan bir video ve kurulu model gerekir.",
                "AI mode needs a video with a short side of 720 pixels or less and an installed model.",
              )}
            </p>
          )}
          {ai && (
            <p className="note">
              {t(
                "Kayıp ayrıntılar birebir geri gelmez. Önizleme birkaç saniye sürer. Dışa aktarma videonun kendisinden çok daha uzun sürer.",
                "Lost detail does not come back exactly. A preview takes seconds; exporting takes much longer than the video itself.",
              )}
            </p>
          )}
          {ai && (
            <>
              <small>{t("GÖRÜNÜM", "LOOK")}</small>
              <div className="sizes looks">
                {[4, 0, 1, 2, 3].map((x) => (
                  <button
                    key={+x}
                    className={look === x ? "active" : ""}
                    aria-pressed={look === x}
                    disabled={
                      !!busy ||
                      (x === 4 && !clip?.animation2) ||
                      (x === 2 && !clip?.detail) ||
                      (x === 3 && !clip?.animation)
                    }
                    onClick={() => {
                      if (look === x) return;
                      setLook(x);
                      show([]);
                      done(false);
                    }}
                  >
                    {x === 4
                      ? t("Maksimum Kalite", "Maximum Quality")
                      : x === 3
                        ? t("Animasyon", "Animation")
                        : x === 2
                          ? t("Detay", "Detail")
                          : x
                            ? t("Keskin", "Sharp")
                            : t("Doğal", "Natural")}
                  </button>
                ))}
              </div>
              {look === 4 && (
                <p className="note">
                  {t(
                    "Her sahnede iki modeli karşılaştırır. Hareket, ince çizgiler, renk ve kontrast için ayarları otomatik seçer. Kısa önizlemede seçim değişebilir.",
                    "Compares two models per scene and adjusts motion, fine lines, color and contrast. A short preview may select a different model.",
                  )}
                </p>
              )}
              {look === 2 && (
                <>
                  <div className="sizes versions">
                    {[5, 6, 7, 8, 9].map((v) => (
                      <button
                        key={String(v)}
                        className={version === v ? "active" : ""}
                        aria-pressed={version === v}
                        disabled={!!busy || (v > 5 && !clip["detail" + v])}
                        onClick={() => {
                          if (version === v) return;
                          setVersion(v);
                          show([]);
                          done(false);
                        }}
                      >
                        {t("Detay", "Detail")} {v}
                      </button>
                    ))}
                  </div>
                  <p className="note">
                    {version === 9
                      ? t(
                          "Deneysel • Yerel GPU ile yavaş çalışır. Üretilen dokular, yüzler ve yazılar gerçeğinden farklı olabilir.",
                          "Experimental • Slow on local GPU. Generated textures, faces and text may be inaccurate.",
                        )
                      : version === 8
                        ? t(
                            "Kenar ve yazı ayrıntıları için komşu karelerden yararlanır. Küçük karakterler hatalı olabilir.",
                            "Uses neighboring frames for edges and lettering. Small characters may be inaccurate.",
                          )
                        : version === 7
                          ? t(
                              "Hareketli karelerde doku ve yazı ayrıntılarını korumak için eğitildi.",
                              "Trained to preserve texture and lettering across moving frames.",
                            )
                          : version === 6
                            ? t(
                                "Yüz, çevre ve yazı modelleri birlikte ince ayarlandı.",
                                "Face, scene and text models were fine-tuned together.",
                              )
                            : t(
                                "Yüz, çevre ve yazı modelleri ayrı eğitildi.",
                                "Face, scene and text models were trained separately.",
                              )}
                  </p>
                  {version !== 9 && (
                    <label className="coreml">
                      <input
                        type="checkbox"
                        checked={accelerate}
                        disabled={!!busy}
                        onChange={(e) => {
                          setAccelerate(e.target.checked);
                          done(false);
                        }}
                      />
                      {t(
                        "Dışa aktarırken Core ML kullan (varsa)",
                        "Use Core ML on export when available",
                      )}
                    </label>
                  )}
                </>
              )}
              {look === 3 && (
                <div className="sizes">
                  {[1, 2].map((n) => (
                    <button
                      key={n}
                      disabled={!!busy || (n === 2 && !clip?.animation2)}
                      aria-pressed={anim === n}
                      className={anim === n ? "active" : ""}
                      onClick={() => {
                        if (n === anim) return;
                        setAnim(n);
                        show([]);
                        done(false);
                      }}
                    >
                      {t("Animasyon", "Animation")} {n}
                    </button>
                  ))}
                </div>
              )}
              {selectable && (
                <div className="sizes">
                  {[false, true].map((v) => (
                    <button
                      key={String(v)}
                      aria-pressed={uhd === v}
                      className={uhd === v ? "active" : ""}
                      disabled={!!busy}
                      onClick={() => {
                        if (v === uhd) return;
                        setUhd(v);
                        show([]);
                        done(false);
                      }}
                    >
                      {v ? "4K" : "1080p"}
                    </button>
                  ))}
                </div>
              )}
              {look === 3 && (
                <p className="note">
                  {anim === 2
                    ? t(
                        "ClarityFrame modeli üç kareyi inceleyerek hareket bulanıklığını azaltır. İnce çizgiler değişebilir.",
                        "ClarityFrame uses three frames to reduce motion blur. Fine lines may change.",
                      )
                    : t(
                        "Hareket yönüne göre bulanıklığı azaltır. Hızlı sahnelerde ince çizgiler değişebilir.",
                        "Reduces blur along the direction of motion. Fine lines may change in fast scenes.",
                      )}
                </p>
              )}
              {look === 1 && (
                <p className="note">
                  {t(
                    "Kenarlar daha sert görünür ama sonuç orijinale daha az benzer.",
                    "Edges look harder, but the result is less like the original.",
                  )}
                </p>
              )}
            </>
          )}
          <label hidden={ai}>
            <div className="row">
              {t("Keskinlik", "Sharpness")}
              <output>{strength}%</output>
            </div>
            <input
              type="range"
              value={strength}
              disabled={!!busy}
              onChange={(e) => {
                level(+e.target.value);
                done(false);
              }}
            />
          </label>
          <small hidden={ai}>{t("ÇIKTI BOYUTU", "OUTPUT SIZE")}</small>
          <div className="sizes" hidden={ai}>
            {[1, 2].map((x) => (
              <button
                key={x}
                className={scale === x ? "active" : ""}
                disabled={!!busy}
                onClick={() => {
                  resize(x);
                  done(false);
                }}
              >
                {x === 1 ? t("Orijinal", "Original") : "2× Lanczos"}
              </button>
            ))}
          </div>
          <div className="row meta">
            MP4 · H.264
            <span>
              {clip &&
                (ai
                  ? (selectable || (look === 2 && version === 9)
                      ? clip.sizes8[Number(selectable && uhd)]
                      : clip.fast
                    ).join(" × ")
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
                  {s.model === "anime" ? "AnimeVideo" : t("Doğal", "Natural")}
                  <br />
                  {t("Kontrast", "Contrast")} +
                  {Math.round((s.contrast - 1) * 100)}% ·{" "}
                  {t("Doygunluk", "Saturation")} +
                  {Math.round((s.saturation - 1) * 100)}%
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
                : t("Dışa aktar", "Export video")}{" "}
              ↗
            </button>
          )}
        </aside>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")).render(<App />);
