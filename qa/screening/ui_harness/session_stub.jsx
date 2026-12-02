// QA-ONLY replacement for src/session.jsx (Clerk sign-in shell). Everything else is the real app.
import React, { createContext, useContext, useEffect, useState } from "react";
import { api, setTokenProvider } from "/@qa-src/api";

const Ctx = createContext(null);
export const QA_USERS = JSON.parse(import.meta.env.VITE_QA_USERS || "{}"); // {label: email}

export function SessionProvider({ children }) {
  const [label, setLabel] = useState(() => {
    const saved = sessionStorage.getItem("qs_as");
    if (saved === "signed-out") return null;
    return Object.hasOwn(QA_USERS, saved) ? saved : Object.keys(QA_USERS)[0];
  });
  const [loaded, setLoaded] = useState(null);
  const [attempt, setAttempt] = useState(0);
  setTokenProvider(async () =>
    label ? `dev:${QA_USERS[label]}:candidate` : null,
  );
  useEffect(() => {
    if (!label) return undefined;
    let active = true;
    api("/me").then(
      (user) => {
        if (active) setLoaded({ label, attempt, user });
      },
      (error) => {
        if (active) setLoaded({ label, attempt, error });
      },
    );
    return () => {
      active = false;
    };
  }, [label, attempt]);
  const switchTo = (next) => {
    setLoaded(null);
    sessionStorage.setItem("qs_as", next ?? "signed-out");
    setLabel(next);
  };
  const value = {
    user: loaded?.user,
    isLoggedIn: true,
    isCandidate: true,
    isEmployer: false,
    signOut: () => switchTo(null),
  };
  return (
    <>
      <div id="qa-bar" style={{ padding: 8, background: "#fee", fontSize: 12 }}>
        QA harness (Clerk bypassed) — acting as{" "}
        {Object.keys(QA_USERS).map((l) => (
          <button
            key={l}
            data-qa-user={l}
            disabled={l === label}
            onClick={() => switchTo(l)}
          >
            {l}
          </button>
        ))}
      </div>
      {label && (loaded?.label !== label || loaded?.attempt !== attempt) && (
        <p role="status">Loading demo account…</p>
      )}
      {label &&
        loaded?.label === label &&
        loaded?.attempt === attempt &&
        (loaded.error ? (
          <p role="alert">
            {loaded.error.message}{" "}
            <button type="button" onClick={() => setAttempt((n) => n + 1)}>
              Retry
            </button>
          </p>
        ) : (
          <Ctx.Provider value={value}>{children}</Ctx.Provider>
        ))}
    </>
  );
}
export const useSession = () => useContext(Ctx);
