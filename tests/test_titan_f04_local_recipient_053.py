from dataclasses import replace
import unittest

from nexus_f04.batch import Link
from nexus_f04.delivery import Delivery, DeliveryAck, DeliveryMismatch, LocalRecipient
from nexus_f04.transfer import Outcome, Task


class LocalRecipient053Test(unittest.TestCase):
    def setUp(self):
        self.body = "  А 🟦\r\n B\x00 e\u0301"
        self.task = Task(Link("a" * 64, 0), 0, self.body)
        self.delivery = Delivery("processor-a", "op-one", self.task)
        self.good = DeliveryAck("op-one", "processor-a", Outcome(self.task.link, self.body, "reject", "receipt-1"))

    def test_refuses_unselected_recipient_before_call(self):
        called = []
        target = LocalRecipient("processor-b", lambda x: called.append(x))
        with self.assertRaises(DeliveryMismatch):
            target(self.delivery)
        self.assertEqual(called, [])

    def test_returns_exact_business_result_instead_of_true(self):
        seen = []
        def receive(delivery):
            seen.append(delivery)
            return self.good
        target = LocalRecipient("processor-a", receive)
        self.assertIs(target(self.delivery), self.good)
        self.assertEqual(self.good.outcome.status, "reject")
        self.assertEqual(seen, [self.delivery])

    def test_refuses_wrong_id_name_link_payload_or_nonack(self):
        wrong = [
            replace(self.good, delivery_id="op-two"),
            replace(self.good, recipient="processor-b"),
            replace(self.good, outcome=replace(self.good.outcome, payload=self.body.strip())),
            replace(self.good, outcome=replace(self.good.outcome, link=Link("b" * 64, 0))),
            True,
        ]
        for value in wrong:
            with self.subTest(value_type=type(value).__name__):
                target = LocalRecipient("processor-a", lambda _: value)
                with self.assertRaises(TypeError if value is True else DeliveryMismatch):
                    target(self.delivery)


if __name__ == "__main__":
    unittest.main()
