import React, { useLayoutEffect } from "react";
import { createRoot } from "react-dom/client";
import parse from "html-react-parser";

function Welcome() {
  return (
    <section id="welcomeState" className="welcome-state">
      <h2>How can we help?</h2>
      <p>Describe your legal matter or start a draft in your preferred language.</p>
      <div className="prompt-grid" id="promptGrid">
        <button type="button" data-prompt="My security deposit was not returned. Help me draft a legal notice.">
          <span>Draft a legal notice</span>
        </button>
        <button type="button" data-prompt="Help me prepare a rent agreement.">
          <span>Create a rent agreement</span>
        </button>
      </div>
    </section>
  );
}

const layout = parse(document.getElementById("workspaceLayout").innerHTML, {
  replace(node) {
    if (node.attribs?.id === "welcomeState") return <Welcome />;
  },
});

function Workspace() {
  useLayoutEffect(() => {
    // The existing controller binds the mounted workspace and handles sessions,
    // streaming, drafting, and uploads through the same FastAPI endpoints.
    const controller = document.createElement("script");
    controller.src = "/frontend-assets/app.js?v=20261126-voice-search";
    document.body.append(controller);
    return () => controller.remove();
  }, []);
  return layout;
}

createRoot(document.getElementById("workspaceRoot")).render(<Workspace />);
