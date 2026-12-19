"use strict";

const form = document.getElementById("message-form");
const input = document.getElementById("question");
const send = document.getElementById("send");
const clearChat = document.getElementById("clear");
const counter = document.getElementById("counter");
const messages = document.getElementById("messages");
const welcome = document.getElementById("welcome");
const statusText = document.getElementById("status");
let pending = false;

function updateComposer() {
    counter.textContent = input.value.length + " / " + input.maxLength;
    send.disabled = pending || !input.value.trim();
    clearChat.disabled = pending || !messages.querySelector(".message");
}

function addMessage(content, role, label) {
    welcome.hidden = true;
    const bubble = document.createElement("article");
    bubble.className = "message " + role;
    const heading = document.createElement("span");
    heading.className = "message-label";
    heading.textContent = label;
    const body = document.createElement("div");
    body.textContent = content; // Treat both questions and AI output as untrusted text.
    bubble.append(heading, body);
    messages.appendChild(bubble);
    messages.scrollTop = messages.scrollHeight;
    updateComposer();
}

input.addEventListener("input", updateComposer);
document.querySelectorAll(".suggestion").forEach((button) => {
    button.addEventListener("click", () => {
        input.value = button.dataset.question;
        updateComposer();
        input.focus();
    });
});

clearChat.addEventListener("click", () => {
    if (pending) return;
    messages.querySelectorAll(".message").forEach((message) => message.remove());
    welcome.hidden = false;
    statusText.textContent = "";
    updateComposer();
    input.focus();
});

input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        if (!send.disabled) form.requestSubmit();
    }
});

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const question = input.value.trim();
    if (pending || !question) return;

    pending = true;
    addMessage(question, "user", "You");
    input.value = "";
    updateComposer();
    statusText.textContent = "Retrieving reference passages and generating a response…";

    try {
        const response = await fetch(form.action, {
            method: "POST",
            body: new URLSearchParams({msg: question}),
        });
        const result = await response.text();
        addMessage(result, response.ok ? "assistant" : "error", response.ok ? "Clinical Companion" : "Request not completed");
    } catch (_error) {
        addMessage("Could not connect to the service. Check your connection and try again.", "error", "Connection issue");
    } finally {
        pending = false;
        statusText.textContent = "";
        updateComposer();
        input.focus();
    }
});

updateComposer();
