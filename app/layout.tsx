import "./globals.css";
import type { ReactNode } from "react";
export const metadata = { title: "Neonatal Risk Lab", description: "Research dashboard for auditable neonatal risk modeling" };
export default function RootLayout({ children }: { children: ReactNode }) { return <html lang="en"><body>{children}</body></html>; }
