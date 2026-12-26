import type { TrendMatch } from "@/shared/types/studio";

interface TrendsAndPrefsPanelProps {
  trends: TrendMatch[];
  preferences: Record<string, unknown>;
  weights: Record<string, number>;
}

export function TrendsAndPrefsPanel({
  trends,
  preferences,
  weights,
}: TrendsAndPrefsPanelProps) {
  return (
    <section className="panel split-columns">
      <div>
        <h2>Curated Trend Library</h2>
        {trends.length === 0 ? (
          <p className="muted">No matching trend records loaded.</p>
        ) : (
          <ul className="trend-list">
            {trends.slice(0, 6).map((t) => (
              <li key={t.entry.trend_id}>
                <div className="trend-head">
                  <strong>{t.entry.title}</strong>
                  <span className={`badge status-${t.freshness_status}`}>
                    {t.freshness_status} · {t.entry.observed_at}
                  </span>
                </div>
                <p className="muted">{t.entry.description}</p>
              </li>
            ))}
          </ul>
        )}
      </div>

      <div>
        <h2>Calibrated Scoring &amp; Creator Preferences</h2>
        <ul className="score-list">
          {Object.entries(weights).map(([k, v]) => (
            <li key={k}>
              <span>{k}</span>
              <div className="bar-track">
                <div className="bar-fill" style={{ width: `${Math.round(v * 200)}%` }} />
              </div>
              <span className="mono">{(v * 100).toFixed(1)}%</span>
            </li>
          ))}
        </ul>
        <pre className="prefs-json">{JSON.stringify(preferences, null, 2)}</pre>
      </div>
    </section>
  );
}
