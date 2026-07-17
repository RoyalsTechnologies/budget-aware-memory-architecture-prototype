const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000';

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}/api${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  if (!res.ok) {
    throw new Error(`API ${res.status}: ${await res.text()}`);
  }
  if (res.status === 204) return null;
  return res.json();
}

export const listTodos = () => request('/todos/');
export const createTodo = (title) =>
  request('/todos/', { method: 'POST', body: JSON.stringify({ title }) });
export const toggleTodo = (id, completed) =>
  request(`/todos/${id}/`, { method: 'PATCH', body: JSON.stringify({ completed }) });
export const deleteTodo = (id) => request(`/todos/${id}/`, { method: 'DELETE' });
