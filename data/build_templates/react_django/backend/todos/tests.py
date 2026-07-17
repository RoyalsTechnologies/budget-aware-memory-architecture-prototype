from django.test import TestCase
from rest_framework.test import APIClient

from .models import Todo


class TodoModelTest(TestCase):
    def test_str_returns_title(self):
        todo = Todo.objects.create(title="write thesis")
        self.assertEqual(str(todo), "write thesis")

    def test_defaults_to_not_completed(self):
        todo = Todo.objects.create(title="draft chapter")
        self.assertFalse(todo.completed)


class TodoApiTest(TestCase):
    def setUp(self):
        self.client = APIClient()

    def test_create_and_list_todos(self):
        resp = self.client.post("/api/todos/", {"title": "buy milk"}, format="json")
        self.assertEqual(resp.status_code, 201, resp.content)
        self.assertEqual(resp.data["title"], "buy milk")
        self.assertFalse(resp.data["completed"])

        resp = self.client.get("/api/todos/")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(resp.data), 1)

    def test_toggle_completed(self):
        todo = Todo.objects.create(title="ship demo")
        resp = self.client.patch(
            f"/api/todos/{todo.id}/", {"completed": True}, format="json"
        )
        self.assertEqual(resp.status_code, 200, resp.content)
        self.assertTrue(resp.data["completed"])

    def test_delete_todo(self):
        todo = Todo.objects.create(title="remove me")
        resp = self.client.delete(f"/api/todos/{todo.id}/")
        self.assertEqual(resp.status_code, 204)
        self.assertEqual(Todo.objects.count(), 0)
