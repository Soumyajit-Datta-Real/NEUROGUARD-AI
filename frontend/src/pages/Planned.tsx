import { PageHeader } from "../components/ui/PageHeader";
import { PlannedPanel } from "../components/ui/PlannedPanel";

type PlannedProps = {
  title: string;
  description: string;
  summary: string;
  missing: string[];
};

/** Route target for a module that does not exist yet. */
export function Planned({ title, description, summary, missing }: PlannedProps) {
  return (
    <div className="space-y-6">
      <PageHeader title={title} description={description} />
      <PlannedPanel title={title} summary={summary} missing={missing} />
    </div>
  );
}
