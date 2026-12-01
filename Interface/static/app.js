async function sendQuery() {
    const inputField = document.getElementById("query-input");
    const query = inputField.value.trim();
    if (!query) return;

    // Get settings
    const top_k = parseInt(document.getElementById("top_k").value);
    const template_name = document.getElementById("template_name").value;
    
    // UI Elements
    const chatHistory = document.getElementById("chat-history");
    const loader = document.getElementById("loader");
    const statusBadge = document.getElementById("status-badge");

    // Add user message to UI
    appendMessage("You", query, "user-msg");
    inputField.value = "";
    
    // Update status
    loader.style.display = "block";
    statusBadge.className = "badge bg-warning text-dark w-100 p-2 fs-6";
    statusBadge.innerText = "Status: Processing...";

    try {
        // Send to FastAPI Backend
        const response = await fetch("/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                query: query,
                top_k: top_k,
                template_name: template_name,
                hybrid: false,
                rerank: false
            })
        });

        const data = await response.json();

        // Format agent response
        let replyHtml = `<p>${data.answer.replace(/\n/g, "<br>")}</p>`;
        
        // Add sources and latency metadata
        if (data.sources && data.sources.length > 0) {
            replyHtml += `<div class="source-text mt-2"><strong>Sources:</strong> ${data.sources.join(" | ")}</div>`;
        }
        replyHtml += `<div class="source-text mt-1"><em>Latency: ${data.latency}s | Rewrite Loops: ${data.loops} | Web Searches: ${data.web_searches}</em></div>`;

        appendMessage("Agent", replyHtml, "agent-msg");

    } catch (error) {
        appendMessage("System", `<span class="text-danger">Error: Could not reach the server. ${error}</span>`, "agent-msg");
    } finally {
        loader.style.display = "none";
        statusBadge.className = "badge bg-success w-100 p-2 fs-6";
        statusBadge.innerText = "Status: Ready";
        chatHistory.scrollTop = chatHistory.scrollHeight; // Auto-scroll
    }
}

function appendMessage(sender, htmlContent, cssClass) {
    const chatHistory = document.getElementById("chat-history");
    // Remove the "Welcome" placeholder if it exists
    if(chatHistory.innerHTML.includes("Welcome!")) {
        chatHistory.innerHTML = "";
    }
    
    const msgDiv = document.createElement("div");
    msgDiv.className = "message";
    msgDiv.innerHTML = `<div class="${cssClass}">${sender}</div><div>${htmlContent}</div>`;
    chatHistory.appendChild(msgDiv);
}

function handleEnter(event) {
    if (event.key === "Enter") {
        sendQuery();
    }
}