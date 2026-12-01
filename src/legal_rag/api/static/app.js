// All server/user text is inserted with textContent, never innerHTML:
// answers can echo scraped web pages, so they must be treated as untrusted.

async function sendQuery() {
    const inputField = document.getElementById("query-input");
    const query = inputField.value.trim();
    if (!query) return;

    const top_k = parseInt(document.getElementById("top_k").value, 10);
    const template_name = document.getElementById("template_name").value;

    const chatHistory = document.getElementById("chat-history");
    const loader = document.getElementById("loader");
    const statusBadge = document.getElementById("status-badge");

    appendMessage("You", "user-msg", [textBlock(query)]);
    inputField.value = "";

    loader.style.display = "block";
    statusBadge.className = "badge bg-warning text-dark w-100 p-2 fs-6";
    statusBadge.innerText = "Status: Processing...";

    try {
        const response = await fetch("/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ query, top_k, template_name, hybrid: false, rerank: false }),
        });

        let data = null;
        try {
            data = await response.json();
        } catch (_) {
            data = null;
        }

        if (!response.ok || !data) {
            const detail = data && data.detail ? JSON.stringify(data.detail) : `HTTP ${response.status}`;
            appendMessage("System", "agent-msg", [textBlock(`Error: ${detail}`, "text-danger")]);
            return;
        }

        const blocks = [textBlock(data.answer || "")];
        if (Array.isArray(data.sources) && data.sources.length > 0) {
            blocks.push(textBlock(`Sources: ${data.sources.join(" | ")}`, "source-text mt-2"));
        }
        const provider = data.llm_provider ? ` | LLM: ${data.llm_provider}` : "";
        blocks.push(textBlock(
            `Latency: ${data.latency}s | Rewrite Loops: ${data.loops} | Web Searches: ${data.web_searches}${provider}`,
            "source-text mt-1 fst-italic"
        ));
        if (data.error) {
            blocks.push(textBlock(`Warning: ${data.error}`, "source-text text-danger mt-1"));
        }
        appendMessage("Agent", "agent-msg", blocks);
    } catch (error) {
        appendMessage("System", "agent-msg", [textBlock(`Error: Could not reach the server. ${error}`, "text-danger")]);
    } finally {
        loader.style.display = "none";
        statusBadge.className = "badge bg-success w-100 p-2 fs-6";
        statusBadge.innerText = "Status: Ready";
        chatHistory.scrollTop = chatHistory.scrollHeight;
    }
}

function textBlock(text, className) {
    const el = document.createElement("div");
    el.style.whiteSpace = "pre-wrap";
    if (className) el.className = className;
    el.textContent = text;
    return el;
}

function appendMessage(sender, cssClass, blocks) {
    const chatHistory = document.getElementById("chat-history");
    if (chatHistory.textContent.includes("Welcome!")) {
        chatHistory.replaceChildren();
    }
    const msgDiv = document.createElement("div");
    msgDiv.className = "message";
    const header = document.createElement("div");
    header.className = cssClass;
    header.textContent = sender;
    msgDiv.appendChild(header);
    blocks.forEach((b) => msgDiv.appendChild(b));
    chatHistory.appendChild(msgDiv);
}

function handleEnter(event) {
    if (event.key === "Enter") {
        sendQuery();
    }
}
