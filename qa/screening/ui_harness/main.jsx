import React from "react";
import { createRoot } from "react-dom/client";
import "/@qa-src/theme.css";
import "/@qa-src/shell.css";
import Portal from "/@qa-src/Portal.jsx";
import { SessionProvider } from "/@qa-src/session.jsx";

if (window.location.pathname === "/")
  window.history.replaceState(null, "", "/career-match");

createRoot(document.getElementById("root")).render(
  <SessionProvider>
    <Portal />
  </SessionProvider>,
);
