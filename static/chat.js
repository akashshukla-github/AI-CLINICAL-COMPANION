"use strict";

const form = document.getElementById("message-form");
const input = document.getElementById("question");
const messages = document.getElementById("messages");
const status = document.getElementById("status");
const send = document.getElementById("send");

function addMessage(text, role, sources = []) {
    const message = document.createElement("div");
    message.className = "message " + role;
    // Text, never HTML: neither user input nor LLM output is trusted markup.
    message.textContent = text;
    if (sources.length > 0) {
        const references = document.createElement("details");
        const heading = document.createElement("summary");
        heading.textContent = "Retrieved references (not verified citations)";
        references.appendChild(heading);
        const list = document.createElement("ul");
        for (const source of sources) {
            const item = document.createElement("li");
            item.textContent = source.document + (source.page === null ? " — page unavailable" : " — page " + source.page);
            list.appendChild(item);
        }
        references.appendChild(list);
        message.appendChild(references);
    }
    messages.appendChild(message);
    messages.scrollTop = messages.scrollHeight;
}

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const question = input.value.trim();
    if (!question || send.disabled) return;
    addMessage(question, "user");
    input.value = "";
    send.disabled = true;
    status.textContent = "Retrieving an answer…";
    try {
        const response = await fetch(form.action, {
            method: "POST",
            body: new URLSearchParams({msg: question}),
        });
        const data = await response.json();
        if (response.ok) {
            addMessage(data.answer, "assistant", data.sources);
        } else {
            addMessage(data.error || "The answer service is unavailable.", "error");
        }
    } catch (_error) {
        addMessage("Could not reach the answer service. Please try again.", "error");
    } finally {
        status.textContent = "";
        send.disabled = false;
        input.focus();
    }
});
