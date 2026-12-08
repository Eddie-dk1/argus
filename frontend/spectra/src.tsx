import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";

type Profile = {
  threshold: number;
  eligible: boolean | null;
  limit: number | null;
  minimumRecall: number | null;
  precision: number | null;
  recall: number | null;
  f1: number | null;
  ap: number | null;
  fp1000: number | null;
  tn: number;
  fp: number;
  fn: number;
  tp: number;
};
type Run = {
  name: string;
  bundle: string;
  manifest: string;
  model: string;
  scenario: string;
  preparation: string;
  role: string;
  source: string;
  profiles: Record<string, Profile>;
};
type Entry = { id: number; name: string };

const num = (n: number | null, digits = 3) =>
  n === null
    ? "н/о"
    : n.toLocaleString("ru-RU", { maximumFractionDigits: digits });
const pct = (n: number | null) => (n === null ? "н/о" : num(100 * n, 2) + "%");
const status = (p: Profile) =>
  p.eligible === null ? "Не задано" : p.eligible ? "Выполнены" : "Не выполнены";
const names: Record<string, string> = {
  hist_gradient_boosting: "Histogram Gradient Boosting",
  random_forest: "Random Forest",
  isolation_forest: "Isolation Forest",
  lstm_autoencoder: "LSTM Autoencoder",
};
const label = (name: string) =>
  name.replace(/^H(\d+)_H0_inner(\d+)$/, "H0 · Фолд $1 / ротация $2");

async function get(path: string, signal: AbortSignal) {
  const response = await fetch("/api/v1/" + path, { signal });
  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.detail || "Не удалось загрузить данные.");
  }
  return response.json();
}

// Each caller is keyed by its selection, so a response belongs to one run or page.
function useRetryableRequest<T>(path: string) {
  const [attempt, setAttempt] = useState(0);
  const [result, setResult] = useState<{ data: T } | { error: string } | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    get(path, controller.signal)
      .then((data: T) => {
        if (!controller.signal.aborted) setResult({ data });
      })
      .catch((error: Error) => {
        if (!controller.signal.aborted) setResult({ error: error.message });
      });
    return () => controller.abort();
  }, [path, attempt]);

  function retry() {
    if (!result || !("error" in result)) return;
    setResult(null);
    setAttempt(attempt + 1);
  }
  return { result, retry, retrying: attempt > 0 && result === null };
}

function RequestStatus({ error, loading, retry, retrying }: {
  error?: string; loading: string; retry: () => void; retrying: boolean;
}) {
  return <>
    {error !== undefined ? <p role="alert">{error}</p> : <p role="status">{loading}</p>}
    {(error !== undefined || retrying) &&
      <button type="button" disabled={retrying} onClick={retry}>Повторить</button>}
  </>;
}

type Kind = "fp" | "fn" | "tp";
type DecisionRow = { score: number; truth: number; decision: number } &
  ({ itemId: string } | { rowNumber: number });
type DecisionPage = {
  source: string;
  total: number;
  items: DecisionRow[];
};
const decisionNames = {
  fp: "Ложные тревоги",
  fn: "Пропущенные положительные окна",
  tp: "Подтверждённые обнаружения",
};
const pageSize = 25;

function Decisions({ id, profile, kind }: { id: number; profile: string; kind: Kind }) {
  const [offset, setOffset] = useState(0);
  return <DecisionResults key={offset} id={id} profile={profile} kind={kind}
    offset={offset} onPage={setOffset} />;
}

function DecisionResults({ id, profile, kind, offset, onPage }: {
  id: number; profile: string; kind: Kind; offset: number; onPage: (offset: number) => void;
}) {
  const query = new URLSearchParams({ profile, kind, offset: String(offset), limit: String(pageSize) });
  const { result, retry, retrying } = useRetryableRequest<DecisionPage>("runs/" + id + "/errors?" + query);
  const page = result && "data" in result ? result.data : null;
  const error = result && "error" in result ? result.error : undefined;

  return <section className="errors">
    <h2>{decisionNames[kind]}</h2>
    {kind === "tp" && <p>История запуска. Подтверждение основано на сохранённой разметке.</p>}
    {!page ? <RequestStatus error={error} loading="Загрузка окон…" retry={retry} retrying={retrying} /> : <>
      {page.total === 0 ? <p>{kind === "tp" ? "В этом профиле подтверждённых обнаружений нет." : "В этом профиле таких ошибок нет."}</p> : <>
        <p>Окна {offset + 1}–{offset + page.items.length} из {num(page.total)}</p>
        <table>
          <thead><tr><th>{kind === "tp" ? "Строка запуска" : "Идентификатор окна"}</th><th>Score</th><th>Метка</th><th>Решение</th></tr></thead>
          <tbody>{page.items.map(row => {
            const reference = "rowNumber" in row ? row.rowNumber : row.itemId;
            return <tr key={reference}>
              <td><code>{reference}</code></td><td>{String(row.score)}</td>
              <td>{row.truth}</td><td>{row.decision}</td>
            </tr>;
          })}</tbody>
        </table>
        {page.total > pageSize && <div className="paging">
          <button disabled={offset === 0} onClick={() => onPage(offset-pageSize)}>Назад</button>
          <button disabled={offset+pageSize >= page.total} onClick={() => onPage(offset+pageSize)}>Далее</button>
        </div>}
      </>}
      <p className="source">Источник решений · <code>{page.source}</code></p>
    </>}
  </section>;
}

function Measurements({ p, run, id, profile }: { p: Profile; run: Run; id: number; profile: string }) {
  const [kind, setKind] = useState<Kind | null>(null);
  function cell(k: Kind) {
    return <button className="error-count" aria-label={decisionNames[k] + ", " + p[k]}
      aria-pressed={kind === k} onClick={() => setKind(k)}>{num(p[k])}</button>;
  }
  return (
    <>
      <div className="sectiontitle">
        <h2>Метрики</h2>
        <span>
          {run.role} · {num(p.tp + p.fp + p.tn + p.fn)} окон
        </span>
      </div>
      <div className="metrics">
        {[
          ["Precision", pct(p.precision)],
          ["Recall", pct(p.recall)],
          ["F1", num(p.f1, 4)],
          ["Average precision", num(p.ap, 4)],
        ].map(([k, v]) => (
          <div key={k}>
            <small>{k}</small>
            <strong>{v}</strong>
          </div>
        ))}
      </div>
      <div className="columns">
        <section>
          <h2>Решения по окнам</h2>
          <table>
            <thead>
              <tr>
                <th>Класс окна</th>
                <th>Тревога</th>
                <th>Без тревоги</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th>Положительный</th>
                <td>{cell("tp")}</td>
                <td>{cell("fn")}</td>
              </tr>
              <tr>
                <th>Фоновый</th>
                <td>{cell("fp")}</td>
                <td>{num(p.tn)}</td>
              </tr>
            </tbody>
          </table>
        </section>
        <section>
          <h2>Рабочая точка</h2>
          <dl>
            <dt>Правило</dt>
            <dd className="mono">score ≥ {String(p.threshold)}</dd>
            <dt>FP / 1000 фоновых окон</dt>
            <dd>{num(p.fp1000, 4)}</dd>
            <dt>Лимит FP / 1000</dt>
            <dd>{p.limit ?? "Не задан"}</dd>
            <dt>Минимальный recall</dt>
            <dd>
              {p.minimumRecall === null ? "Не задан" : pct(p.minimumRecall)}
            </dd>
          </dl>
        </section>
      </div>
      <p className="source">
        Источник метрик · <code>{run.source}</code>
      </p>
      {kind && <Decisions key={kind} kind={kind} id={id} profile={profile} />}
    </>
  );
}
function RunOverview({ id }: { id: number }) {
  const [profile, setProfile] = useState("");
  const { result, retry, retrying } = useRetryableRequest<Run>("runs/" + id);
  if (!result || "error" in result) {
    return <RequestStatus error={result?.error} loading="Загрузка метаданных…"
      retry={retry} retrying={retrying} />;
  }
  const run = result.data;
  return (
    <>
      <div className="identity">
        <strong>{names[run.model] ?? run.model}</strong>
        <span>{run.scenario}</span>
        <span>
          {run.role === "calibration"
            ? "Калибровочная часть"
            : "Валидационная часть"}
        </span>
      </div>
      <h2>Профиль решения</h2>
      <fieldset>
        <legend className="sr">Профиль решения</legend>
        {Object.entries(run.profiles).map(([key, p]) => (
          <label
            className={"profile " + (key === profile ? "chosen" : "")}
            key={key}
          >
            <input
              type="radio"
              name="profile"
              value={key}
              checked={key === profile}
              onChange={() => setProfile(key)}
            />
            <span className="mono">{key}</span>
            <small>
              {p.limit === null
                ? "Цель по F1"
                : "Лимит " + p.limit + " FP / 1000"}
            </small>
          </label>
        ))}
      </fieldset>
      {profile ? (
        <div aria-live="polite">
          <p
            className={
              run.profiles[profile].eligible === false
                ? "warning"
                : "status"
            }
          >
            Критерии пригодности · {status(run.profiles[profile])}
          </p>
          <Measurements key={id + "/" + profile} p={run.profiles[profile]} run={run} id={id} profile={profile} />
        </div>
      ) : (
        <p className="hint">
          Выберите профиль, чтобы увидеть сохранённый порог и метрики.
        </p>
      )}
      <details>
        <summary>Происхождение данных</summary>
        <dl>
          <dt>Запуск</dt>
          <dd>{run.bundle}</dd>
          <dt>Подготовка данных</dt>
          <dd>{run.preparation}</dd>
          <dt>SHA-256 манифеста</dt>
          <dd>{run.manifest}</dd>
        </dl>
      </details>
    </>
  );
}

function App() {
  const [entries, setEntries] = useState<Entry[]>([]);
  const [id, setId] = useState<number | null>(null);
  const [error, setError] = useState("");
  const [empty, setEmpty] = useState(false);
  useEffect(() => {
    const c = new AbortController();
    get("runs", c.signal)
      .then((list: Entry[]) => {
        if (c.signal.aborted) return;
        setEntries(list);
        setEmpty(!list.length);
        setId(list[0]?.id ?? null);
      })
      .catch((e) => {
        if (!c.signal.aborted) setError(e.message);
      });
    return () => c.abort();
  }, []);
  return (
    <div className="shell">
      <aside>
        <div className="brand">
          Argus<span>Spectra Lab</span>
        </div>
        <nav aria-label="Разделы">
          <span aria-current="page">Обзор запусков</span>
        </nav>
      </aside>
      <main>
        <header>
          <span>
            Spectra Lab <b>/</b> Обзор
          </span>
          <span className="local">Локальный просмотр</span>
        </header>
        <article>
          <h1>Замороженный запуск</h1>
          {entries.length > 0 && (
            <label className="picker">
              Запуск
              <select
                value={id ?? ""}
                onChange={(e) => setId(Number(e.target.value))}
              >
                {entries.map((r) => (
                  <option key={r.id} value={r.id}>
                    {label(r.name)}
                  </option>
                ))}
              </select>
            </label>
          )}
          {error ? <p role="alert">{error}</p> : id !== null ? (
            <RunOverview key={id} id={id} />
          ) : (
            <p role="status">{empty ? "Нет зарегистрированных запусков." : "Загрузка метаданных…"}</p>
          )}
        </article>
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
