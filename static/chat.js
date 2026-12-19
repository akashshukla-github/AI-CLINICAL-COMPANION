"use strict";

const form = document.getElementById("message-form");
const input = document.getElementById("question");
const messages = document.getElementById("messages");
const status = document.getElementById("status");
const send = document.getElementById("send");

function addMessage(text, role) {
    const message = document.createElement("div");
    message.className = "message " + role;
    // Text, never HTML: neither user input nor LLM output is trusted markup.
    message.textContent = text;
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
        const answer = await response.text();
        addMessage(answer, response.ok ? "assistant" : "error");
    } catch (_error) {
        addMessage("Could not reach the answer service. Please try again.", "error");
    } finally {
        status.textContent = "";
        send.disabled = false;
        input.focus();
    }
});
