import unittest
from unittest.mock import MagicMock, patch

import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from Models.navigation_contract import NavigationAction
from Services.navigation import DESTINATIONS, LABELS, NavigationDecision, navigation_policy


class NavigationPolicyTests(unittest.TestCase):
    def decide(self, utterance, predicted='bolsas'):
        scores = torch.full((len(LABELS),), 0.01)
        scores[LABELS.index(predicted)] = 0.93
        return navigation_policy(utterance, scores, 0.55, 0.10)

    def test_explicit_request_returns_only_the_catalog_destination(self):
        decision = self.decide('Dor, abra a página de bolsas')
        self.assertEqual(decision.action.destination_id, 'bolsas')
        self.assertEqual(str(decision.action.url), DESTINATIONS['bolsas'].url)

    def test_information_and_explicit_links_do_not_trigger_navigation(self):
        for utterance in (
            'Quais bolsas existem?', 'Mostra quais bolsas existem',
            'Posso me inscrever usando a nota do Enem?',
            'Não abra a página de bolsas', 'Abra https://example.com/bolsas',
        ):
            with self.subTest(utterance=utterance):
                self.assertIsNone(self.decide(utterance))

    def test_ambiguous_and_out_of_catalog_requests_ask_for_one_destination(self):
        for utterance in ('Abra a página', 'Abra as bolsas ou os cursos', 'Abra o Google'):
            with self.subTest(utterance=utterance):
                self.assertIsNone(self.decide(utterance).action)


class NavigationRouteTests(unittest.TestCase):
    def setUp(self):
        from Controllers.LLM import coordinatorController as controller
        from Routes.llmRoute import router

        self.controller = controller
        app = FastAPI()
        app.include_router(router, prefix='/llm')
        self.navigator = MagicMock()
        app.state.voice_navigator = self.navigator
        app.state.llm = {'model': 'test'}
        self.client = TestClient(app)
        self.chat_id = '90c36ab5-1ae3-4c3e-96eb-bc0b7d6da8b5'
        self.store = MagicMock()
        self.store.create_chat.return_value = self.chat_id
        self.store.snapshot.return_value = ([], 0)
        self.addCleanup(patch.stopall)
        self.rag = patch.object(controller, 'coordinator_agent', return_value='Resposta informativa.').start()
        patch.object(controller, 'ChatStore', return_value=self.store).start()
        patch.object(controller, 'encrypted', return_value='id-teste').start()

    def test_action_is_returned_after_the_turn_is_saved(self):
        destination = DESTINATIONS['bolsas']
        self.navigator.resolve.return_value = NavigationDecision(
            'Vou abrir Bolsas e financiamentos.', NavigationAction(destination_id='bolsas', url=destination.url),
        )
        query = 'Abra a página de bolsas'
        result = self.client.post('/llm/chat', json={'search': query})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()['action'], {
            'type': 'navigate', 'destination_id': 'bolsas', 'url': destination.url,
        })
        self.store.save_turn.assert_called_once_with(
            'id-teste', self.chat_id, query, 'Vou abrir Bolsas e financiamentos.', expected_version=0,
        )
        self.rag.assert_not_called()

    def test_information_keeps_the_original_coordinator_and_response_shape(self):
        self.navigator.resolve.return_value = None
        result = self.client.post('/llm/chat', json={'search': 'Quais bolsas existem?'})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(set(result.json()), {'chat_id', 'query', 'response'})
        self.rag.assert_called_once()

    def test_conflict_does_not_expose_an_uncommitted_navigation_action(self):
        self.navigator.resolve.return_value = NavigationDecision(
            'Vou abrir Bolsas e financiamentos.',
            NavigationAction(destination_id='bolsas', url=DESTINATIONS['bolsas'].url),
        )
        self.store.save_turn.side_effect = self.controller.ConcurrentChatError()
        result = self.client.post('/llm/chat', json={'search': 'Abra a página de bolsas'})
        self.assertEqual(result.status_code, 409)
        self.assertNotIn('action', result.json())
