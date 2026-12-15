(() => {
  const $ = (id) => document.getElementById(id);
  const STORAGE_KEY = "nexus.conversations.v1";
  const SETTINGS_KEY = "nexus.settings.v1";
  let chats = load(STORAGE_KEY, []);
  let activeId = chats[0]?.id ?? null;
  let mode = "local";
  let busy = false;

  function load(key, fallback) {
    try { const value = JSON.parse(localStorage.getItem(key)); return value ?? fallback; }
    catch { return fallback; }
  }
  function save() { localStorage.setItem(STORAGE_KEY, JSON.stringify(chats)); }
  function currentChat() { return chats.find(chat => chat.id === activeId); }
  function makeId() { return Date.now().toString(36) + Math.random().toString(36).slice(2, 8); }
  function escapeHtml(value) {
    return String(value).replace(/[&<>"']/g, ch => ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;" }[ch]));
  }
  function apiBase() {
    const settings = load(SETTINGS_KEY, {});
    return (settings.apiUrl || "http://127.0.0.1:8000").replace(/\/$/, "");
  }
  function renderChats(filter = "") {
    const list = $("chatList");
    const q = filter.trim().toLowerCase();
    list.innerHTML = "";
    chats.filter(chat => chat.title.toLowerCase().includes(q)).forEach(chat => {
      const item = document.createElement("div");
      item.className = "chat-item" + (chat.id === activeId ? " active" : "");
      const title = document.createElement("button");
      title.className = "chat-item";
      title.style.cssText = "padding:0;min-width:0;flex:1;background:transparent";
      title.innerHTML = '<span>◷</span><span class="chat-title"></span>';
      title.querySelector(".chat-title").textContent = chat.title;
      title.addEventListener("click", () => { activeId = chat.id; render(); closeSidebar(); });
      const remove = document.createElement("button");
      remove.className = "delete-chat"; remove.type = "button"; remove.textContent = "×"; remove.title = "Удалить чат";
      remove.addEventListener("click", event => { event.stopPropagation(); chats = chats.filter(x => x.id !== chat.id); if (activeId === chat.id) activeId = chats[0]?.id ?? null; save(); render(); });
      item.append(title, remove); list.append(item);
    });
    if (!list.children.length) {
      const empty = document.createElement("div"); empty.style.cssText = "padding:10px;color:#777d87;font-size:12px"; empty.textContent = q ? "Ничего не найдено" : "Пока нет диалогов"; list.append(empty);
    }
  }
  function renderMessages() {
    const host = $("messages"); host.innerHTML = "";
    const chat = currentChat();
    if (!chat || !chat.messages.length) {
      $("welcome").classList.remove("hidden");
      return;
    }
    $("welcome").classList.add("hidden");
    chat.messages.forEach(message => {
      const row = document.createElement("article");
      row.className = "message " + (message.role === "user" ? "user" : "assistant") + (message.error ? " error" : "");
      if (message.role === "assistant") {
        const avatar = document.createElement("div"); avatar.className = "message-avatar"; avatar.textContent = "N"; row.append(avatar);
      }
      const body = document.createElement("div"); body.className = "bubble"; body.textContent = message.content;
      row.append(body); host.append(row);
    });
    host.scrollTop = host.scrollHeight;
  }
  function render() { renderChats($("searchChats").value); renderMessages(); }
  function newChat() {
    activeId = null; $("promptInput").value = ""; render(); $("promptInput").focus(); closeSidebar();
  }
  function ensureChat(firstMessage) {
    let chat = currentChat();
    if (!chat) {
      chat = { id: makeId(), title: firstMessage.slice(0, 42) || "Новый чат", messages: [], updatedAt: Date.now() };
      chats.unshift(chat); activeId = chat.id;
    }
    return chat;
  }
  function addMessage(role, content, error = false) {
    const chat = currentChat();
    if (!chat) return;
    chat.messages.push({ role, content, error, createdAt: Date.now() });
    chat.updatedAt = Date.now(); save(); render();
  }
  async function sendMessage(text) {
    const content = text.trim();
    if (!content || busy) return;
    const chat = ensureChat(content);
    if (!chat.messages.length) chat.title = content.slice(0, 42);
    $("welcome").classList.add("hidden");
    $("promptInput").value = ""; resizeInput();
    addMessage("user", content);
    busy = true; $("sendButton").disabled = true;
    const pending = document.createElement("article");
    pending.className = "message assistant"; pending.id = "pendingMessage";
    pending.innerHTML = '<div class="message-avatar">N</div><div class="bubble">Обрабатываю запрос…</div>';
    $("messages").append(pending);
    try {
      const response = await fetch(apiBase() + "/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: content, conversation_id: activeId, mode })
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.detail || data.message || ("Ошибка API: " + response.status));
      addMessage("assistant", data.answer || "Сервер вернул пустой ответ.");
    } catch (error) {
      addMessage("assistant", "Не удалось получить ответ от NEXUS. " + error.message + "\n\nИнтерфейс работает, но модель ещё не подключена. Запусти API и настрой адаптер модели в серверной части.", true);
      setConnection(false, "API недоступен");
    } finally {
      $("pendingMessage")?.remove();
      busy = false; $("sendButton").disabled = false; $("promptInput").focus();
    }
  }
  function resizeInput() {
    const input = $("promptInput"); input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 180) + "px";
  }
  function setConnection(ok, label) {
    $("connectionLabel").textContent = label;
    document.querySelectorAll(".status-dot").forEach(dot => { if (dot.closest(".local-status") || dot.closest(".model-pill")) dot.classList.toggle("online", ok); });
    if ($("apiStatus")) $("apiStatus").textContent = label;
  }
  async function checkApi() {
    $("apiStatus").textContent = "Проверка…";
    try {
      const response = await fetch(apiBase() + "/health");
      if (!response.ok) throw new Error("HTTP " + response.status);
      const data = await response.json();
      setConnection(true, data.model_loaded ? "API подключён · модель готова" : "API подключён · модель не настроена");
    } catch (error) { setConnection(false, "Не удалось подключиться: " + error.message); }
  }
  function openSettings() {
    const settings = load(SETTINGS_KEY, {});
    $("apiUrl").value = settings.apiUrl || "http://127.0.0.1:8000";
    $("settingsModal").classList.remove("hidden");
  }
  function closeSidebar() { $("sidebar").classList.remove("open"); }

  $("newChat").addEventListener("click", newChat);
  $("searchChats").addEventListener("input", event => renderChats(event.target.value));
  $("sendButton").addEventListener("click", () => sendMessage($("promptInput").value));
  $("promptInput").addEventListener("input", resizeInput);
  $("promptInput").addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); sendMessage($("promptInput").value); }
  });
  document.querySelectorAll(".suggestion").forEach(button => button.addEventListener("click", () => { $("promptInput").value = button.dataset.prompt; resizeInput(); $("promptInput").focus(); }));
  $("modeButton").addEventListener("click", () => $("modeMenu").classList.toggle("hidden"));
  $("modeMenu").querySelectorAll("button").forEach(button => button.addEventListener("click", () => {
    mode = button.dataset.mode; $("modeLabel").textContent = mode === "local" ? "Локальный" : "Гибридный"; $("modeMenu").classList.add("hidden");
  }));
  $("settingsButton").addEventListener("click", openSettings);
  $("topSettings").addEventListener("click", openSettings);
  $("closeSettings").addEventListener("click", () => $("settingsModal").classList.add("hidden"));
  $("settingsModal").addEventListener("click", event => { if (event.target === $("settingsModal")) $("settingsModal").classList.add("hidden"); });
  $("saveSettings").addEventListener("click", () => {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify({ apiUrl: $("apiUrl").value.trim() || "http://127.0.0.1:8000" }));
    $("settingsModal").classList.add("hidden"); checkApi();
  });
  $("checkApi").addEventListener("click", checkApi);
  $("openSidebar").addEventListener("click", () => $("sidebar").classList.add("open"));
  $("closeSidebar").addEventListener("click", closeSidebar);
  document.addEventListener("keydown", event => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") { event.preventDefault(); newChat(); }
    if (event.key === "Escape") { $("settingsModal").classList.add("hidden"); closeSidebar(); }
  });
  render();
  checkApi();
})();
