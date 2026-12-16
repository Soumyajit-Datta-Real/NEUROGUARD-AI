export type PlannedPage = {
  title: string;
  description: string;
  summary: string;
  missing: string[];
};

export type PlannedRoute = {
  path: string;
  page: PlannedPage;
};

export const plannedRoutes: PlannedRoute[] = [];
