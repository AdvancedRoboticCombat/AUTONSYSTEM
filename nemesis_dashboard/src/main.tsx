import { createRoot } from "react-dom/client";
import App from "./App.tsx";
// Bundled local fonts for offline operation on the isolated camera/pit network
import "@fontsource/rajdhani/500.css";
import "@fontsource/rajdhani/600.css";
import "@fontsource/rajdhani/700.css";
import "@fontsource/share-tech-mono/400.css";
import "./index.css";

createRoot(document.getElementById("root")!).render(<App />);
