// static/js/main.js

// --- Voice Recording State ---
let isRecording = false;
let mediaRecorder;
let audioChunks = [];

// --- Chat Functions ---
async function handleVoiceInput() {
    const voiceBtn = document.getElementById('voice-btn');
    if (!isRecording) {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            mediaRecorder = new MediaRecorder(stream);
            mediaRecorder.start();
            isRecording = true;
            voiceBtn.textContent = '...';
            voiceBtn.style.color = 'red';
            audioChunks = [];
            mediaRecorder.addEventListener("dataavailable", event => audioChunks.push(event.data));
        } catch (err) {
            console.error("Error accessing microphone:", err);
            alert("Could not access the microphone. Please grant permission.");
        }
    } else {
        mediaRecorder.stop();
        isRecording = false;
        voiceBtn.textContent = '🎤';
        voiceBtn.style.color = '';
        mediaRecorder.addEventListener("stop", () => {
            const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
            sendAudioToServer(audioBlob);
        });
    }
}

async function sendAudioToServer(audioBlob) {
    const chatWindow = document.getElementById('chat-window');
    const formData = new FormData();
    formData.append("audio_data", audioBlob);

    addMessageToChat('Thinking...', 'bot-message');

    try {
        const response = await fetch('/ask_voice_chatbot', { method: 'POST', body: formData });
        // Remove "Thinking..." message by selecting the last element
        chatWindow.removeChild(chatWindow.lastChild);
        const data = await response.json();

        if (response.ok) {
            addMessageToChat(`🎤: ${data.user_text}`, 'user-message');
            addMessageToChat(`🤖: ${data.bot_text}`, 'bot-message');
            const audio = new Audio(data.audio_url);
            audio.play();
        } else {
            addMessageToChat(data.bot_text || "An unknown error occurred.", 'bot-message');
        }
    } catch (error) {
        console.error("Error sending audio:", error);
        chatWindow.removeChild(chatWindow.lastChild);
        addMessageToChat("Error connecting to the server.", 'bot-message');
    }
}

async function sendMessage() {
    const userInput = document.getElementById('user-message');
    const message = userInput.value.trim();
    if (!message) return;

    addMessageToChat(message, 'user-message');
    userInput.value = '';

    const response = await fetch('/ask_chatbot', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: message })
    });
    const data = await response.json();
    addMessageToChat(data.response, 'bot-message');
}

function addMessageToChat(text, className) {
    const chatWindow = document.getElementById('chat-window');
    const messageDiv = document.createElement('div');
    messageDiv.className = className;
    messageDiv.textContent = text;
    chatWindow.appendChild(messageDiv);
    chatWindow.scrollTop = chatWindow.scrollHeight;
}

// --- Live Notification Function ---
async function updateNotifications() {
    try {
        const response = await fetch('/get_notifications');
        const notifications = await response.json();
        const listElement = document.getElementById('notifications-list');
        listElement.innerHTML = '';

        if (notifications.length === 0) {
            listElement.innerHTML = '<p>No new notifications.</p>';
        } else {
            notifications.forEach(notif => {
                const p = document.createElement('p');
                p.textContent = notif;
                listElement.appendChild(p);
            });
        }
    } catch (error) {
        console.error('Failed to fetch notifications:', error);
    }
}

// --- PWA Service Worker Registration ---
if ('serviceWorker' in navigator) {
    window.addEventListener('load', () => {
        navigator.serviceWorker.register('/service-worker.js')
            .then(reg => console.log('Service Worker registered!', reg))
            .catch(err => console.log('Service Worker registration failed: ', err));
    });
}

// --- Initializers ---
setInterval(updateNotifications, 5000);
document.addEventListener('DOMContentLoaded', updateNotifications);