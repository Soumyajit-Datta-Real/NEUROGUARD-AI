declare module "plotly.js-dist-min" {
  type PlotlyElement = HTMLElement;

  const Plotly: {
    newPlot: (
      element: PlotlyElement,
      data: unknown[],
      layout?: unknown,
      config?: unknown,
    ) => Promise<unknown>;
    react: (
      element: PlotlyElement,
      data: unknown[],
      layout?: unknown,
      config?: unknown,
    ) => Promise<unknown>;
    purge: (element: PlotlyElement) => void;
  };

  export default Plotly;
}
