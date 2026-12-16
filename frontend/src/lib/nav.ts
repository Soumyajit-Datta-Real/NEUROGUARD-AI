import {
  Activity,
  BarChart3,
  Brain,
  Database,
  FilePlus2,
  FileText,
  LayoutDashboard,
  Settings,
  Waves,
  type LucideIcon,
} from "lucide-react";

export type NavItem = {
  path: string;
  label: string;
  icon: LucideIcon;
  /** True when the module is built and usable. False items show a planned notice. */
  ready: boolean;
};

export const NAV_ITEMS: NavItem[] = [
  { path: "/", label: "Overview", icon: LayoutDashboard, ready: true },
  { path: "/workstation", label: "EEG Workstation", icon: Waves, ready: true },
  { path: "/upload", label: "Upload Recordings", icon: FilePlus2, ready: true },
  { path: "/analysis", label: "AI Analysis", icon: Activity, ready: true },
  { path: "/analytics", label: "Research Analytics", icon: BarChart3, ready: true },
  { path: "/models", label: "Model Laboratory", icon: Brain, ready: true },
  { path: "/reports", label: "Reports", icon: FileText, ready: true },
  { path: "/datasets", label: "Dataset Information", icon: Database, ready: true },
  { path: "/settings", label: "Settings", icon: Settings, ready: true },
];
