import { Sun, Moon, Monitor } from "lucide-react";
import { useTheme } from "@/lib/theme";

/** Compact light → dark → system cycle button. */
export function ThemeToggle({ className = "" }: { className?: string }) {
  const { theme, cycle } = useTheme();
  const Icon = theme === "light" ? Sun : theme === "dark" ? Moon : Monitor;
  const label = theme === "light" ? "Light" : theme === "dark" ? "Dark" : "System";
  return (
    <button
      onClick={cycle}
      title={`Theme: ${label} (click to change)`}
      aria-label={`Theme: ${label}`}
      className={`grid size-9 place-items-center rounded-lg text-muted-foreground transition-colors hover:bg-accent hover:text-foreground ${className}`}
    >
      <Icon className="size-[18px]" />
    </button>
  );
}
