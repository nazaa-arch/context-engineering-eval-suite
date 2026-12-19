import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Context Engineering Evaluation & Benchmark Suite",
  description:
    "Interactive benchmark dashboard for chunking, prompt packing, and context compression strategies.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
