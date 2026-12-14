import { api } from "../lib/api";
import { useApi } from "../lib/useApi";
import { Card } from "../components/ui/Card";
import { PageHeader } from "../components/ui/PageHeader";
import { StatusDot } from "../components/ui/StatusDot";

export function Settings() {
  const info = useApi(api.systemInfo);
  const health = useApi(api.health);

  return (
    <div className="space-y-6">
      <PageHeader
        title="Settings"
        description="Read-only view of the running configuration. Values come from backend/.env. Edit that file and restart the backend to change them."
      />

      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Runtime">
          {info.error && <p className="text-sm text-danger">{info.error}</p>}
          {info.data && (
            <dl className="space-y-2 text-sm">
              {[
                ["Application", info.data.app],
                ["Version", info.data.version],
                ["Environment", info.data.environment],
                ["Python", info.data.python_version],
                ["API prefix", info.data.api_prefix],
                ["Frontend API base", api.baseUrl],
              ].map(([k, v]) => (
                <div key={k} className="flex justify-between gap-4">
                  <dt className="text-ink-muted">{k}</dt>
                  <dd className="font-mono text-xs text-ink">{v}</dd>
                </div>
              ))}
            </dl>
          )}
        </Card>

        <Card title="Storage paths">
          {info.data ? (
            <dl className="space-y-2 text-sm">
              {Object.entries(info.data.paths).map(([k, v]) => (
                <div key={k}>
                  <dt className="text-[10px] tracking-widest text-ink-dim uppercase">
                    {k}
                  </dt>
                  <dd className="mt-0.5 break-all font-mono text-xs text-ink-muted">
                    {v}
                  </dd>
                </div>
              ))}
            </dl>
          ) : (
            <p className="text-sm text-ink-muted">Reading configuration...</p>
          )}
        </Card>

        <Card title="Module availability">
          {health.data ? (
            <ul className="space-y-2 text-sm">
              {Object.entries(info.data?.features ?? {}).map(([name, on]) => (
                <li key={name} className="flex items-center justify-between">
                  <span className="font-mono text-xs text-ink-muted">{name}</span>
                  <StatusDot state={on ? "ok" : "idle"} label={on ? "built" : "planned"} />
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-sm text-ink-muted">Reading status...</p>
          )}
        </Card>

        <Card title="API documentation">
          <p className="text-sm text-ink-muted">
            The OpenAPI reference is served by the backend.
          </p>
          <a
            href={`${api.baseUrl.replace(/\/api\/v1$/, "")}/api/docs`}
            target="_blank"
            rel="noreferrer"
            className="mt-2 inline-block font-mono text-xs text-cyan-accent hover:underline"
          >
            /api/docs
          </a>
        </Card>
      </div>
    </div>
  );
}
