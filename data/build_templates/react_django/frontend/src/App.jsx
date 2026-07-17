import React, { useEffect, useState } from 'react';
import { listTodos, createTodo, toggleTodo, deleteTodo } from './api.js';

export default function App() {
  const [todos, setTodos] = useState([]);
  const [title, setTitle] = useState('');
  const [error, setError] = useState(null);

  const refresh = () => listTodos().then(setTodos).catch((e) => setError(e.message));

  useEffect(() => {
    refresh();
  }, []);

  const onAdd = async (e) => {
    e.preventDefault();
    if (!title.trim()) return;
    try {
      await createTodo(title.trim());
      setTitle('');
      refresh();
    } catch (e) {
      setError(e.message);
    }
  };

  return (
    <main style={{ maxWidth: 480, margin: '40px auto', fontFamily: 'system-ui' }}>
      <h1>mydailywork</h1>
      {error && <p style={{ color: 'crimson' }}>{error}</p>}
      <form onSubmit={onAdd} style={{ display: 'flex', gap: 8 }}>
        <input
          value={title}
          onChange={(e) => setTitle(e.target.value)}
          placeholder="What needs doing?"
          style={{ flex: 1, padding: 8 }}
        />
        <button type="submit">Add</button>
      </form>
      <ul style={{ listStyle: 'none', padding: 0, marginTop: 16 }}>
        {todos.map((todo) => (
          <li
            key={todo.id}
            style={{ display: 'flex', alignItems: 'center', gap: 8, padding: '6px 0' }}
          >
            <input
              type="checkbox"
              checked={todo.completed}
              onChange={() => toggleTodo(todo.id, !todo.completed).then(refresh)}
            />
            <span style={{ flex: 1, textDecoration: todo.completed ? 'line-through' : 'none' }}>
              {todo.title}
            </span>
            <button onClick={() => deleteTodo(todo.id).then(refresh)}>Delete</button>
          </li>
        ))}
      </ul>
    </main>
  );
}
