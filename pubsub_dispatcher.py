"""
GCP Pub/Sub Event Dispatcher
Demonstrates: topic management, subscription routing, message deduplication,
dead letter handling, and delivery tracking — Opus AI Engineer POC.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class MessageStatus(Enum):
    PENDING = "pending"
    DELIVERED = "delivered"
    FAILED = "failed"
    DEAD_LETTERED = "dead_lettered"
    DEDUPLICATED = "deduplicated"       # dropped as duplicate


class SubscriptionFilter(Enum):
    ALL = "all"                         # all messages
    BY_ATTRIBUTE = "by_attribute"       # filter on message attributes
    BY_TYPE = "by_type"                 # filter on message_type field


@dataclass
class PubSubMessage:
    message_id: str
    topic: str
    data: dict
    message_type: str = "default"
    attributes: dict = field(default_factory=dict)
    delivery_attempt: int = 0
    status: MessageStatus = MessageStatus.PENDING

    def to_dict(self) -> dict:
        return {
            "message_id": self.message_id,
            "topic": self.topic,
            "message_type": self.message_type,
            "status": self.status.value,
            "delivery_attempt": self.delivery_attempt,
        }


@dataclass
class Subscription:
    subscription_id: str
    topic: str
    filter_type: SubscriptionFilter = SubscriptionFilter.ALL
    filter_value: str = ""          # value to match for BY_ATTRIBUTE/BY_TYPE
    filter_attribute_key: str = ""  # attribute key to match for BY_ATTRIBUTE
    max_delivery_attempts: int = 5

    def matches(self, message: PubSubMessage) -> bool:
        if self.filter_type == SubscriptionFilter.ALL:
            return True
        if self.filter_type == SubscriptionFilter.BY_TYPE:
            return message.message_type == self.filter_value
        if self.filter_type == SubscriptionFilter.BY_ATTRIBUTE:
            return message.attributes.get(self.filter_attribute_key) == self.filter_value
        return False


@dataclass
class DeliveryResult:
    message_id: str
    subscription_id: str
    status: MessageStatus
    attempt: int

    def to_dict(self) -> dict:
        return {
            "message_id": self.message_id,
            "subscription_id": self.subscription_id,
            "status": self.status.value,
            "attempt": self.attempt,
        }


class PubSubDispatcher:
    """
    GCP Pub/Sub-style event dispatcher:
    - Topic creation and message publishing
    - Subscription routing with filter support (ALL / BY_TYPE / BY_ATTRIBUTE)
    - Message deduplication (message_id-based, per topic)
    - Retry logic with configurable max delivery attempts
    - Dead letter queue for undeliverable messages
    - Delivery metrics: throughput, dead letter rate, duplication rate
    """

    def __init__(self):
        self._topics: set[str] = set()
        self._subscriptions: list[Subscription] = []
        self._seen_ids: dict[str, set[str]] = {}     # topic → set of message_ids
        self._dead_letter: list[PubSubMessage] = []
        self._delivery_log: list[DeliveryResult] = []
        self._published: list[PubSubMessage] = []

    def create_topic(self, topic: str) -> None:
        self._topics.add(topic)
        self._seen_ids[topic] = set()

    def subscribe(self, subscription: Subscription) -> None:
        if subscription.topic not in self._topics:
            raise ValueError(f"Topic '{subscription.topic}' does not exist.")
        self._subscriptions.append(subscription)

    def publish(self, message: PubSubMessage) -> bool:
        """
        Publish a message to its topic.
        Returns False if the topic doesn't exist or message is a duplicate.
        """
        if message.topic not in self._topics:
            return False

        # Deduplication check
        if message.message_id in self._seen_ids[message.topic]:
            message.status = MessageStatus.DEDUPLICATED
            self._published.append(message)
            return False

        self._seen_ids[message.topic].add(message.message_id)
        self._published.append(message)
        return True

    def dispatch(self, message: PubSubMessage, fail_subscriber_ids: set[str] = None) -> list[DeliveryResult]:
        """
        Dispatch a message to all matching subscriptions.
        `fail_subscriber_ids` simulates delivery failures for testing.
        Returns list of DeliveryResult per matching subscription.
        """
        if fail_subscriber_ids is None:
            fail_subscriber_ids = set()

        results: list[DeliveryResult] = []
        matching = [s for s in self._subscriptions if s.topic == message.topic and s.matches(message)]

        for sub in matching:
            delivered = False
            for attempt in range(1, sub.max_delivery_attempts + 1):
                message.delivery_attempt = attempt
                if sub.subscription_id not in fail_subscriber_ids:
                    message.status = MessageStatus.DELIVERED
                    result = DeliveryResult(
                        message_id=message.message_id,
                        subscription_id=sub.subscription_id,
                        status=MessageStatus.DELIVERED,
                        attempt=attempt,
                    )
                    self._delivery_log.append(result)
                    results.append(result)
                    delivered = True
                    break

            if not delivered:
                message.status = MessageStatus.DEAD_LETTERED
                self._dead_letter.append(message)
                result = DeliveryResult(
                    message_id=message.message_id,
                    subscription_id=sub.subscription_id,
                    status=MessageStatus.DEAD_LETTERED,
                    attempt=sub.max_delivery_attempts,
                )
                self._delivery_log.append(result)
                results.append(result)

        return results

    def get_dead_letter_queue(self) -> list[PubSubMessage]:
        return list(self._dead_letter)

    def get_delivery_log(self) -> list[DeliveryResult]:
        return list(self._delivery_log)

    def metrics(self) -> dict:
        total = len(self._delivery_log)
        if total == 0:
            return {"total_deliveries": 0, "success_rate_pct": 100.0, "dead_letter_count": 0}
        delivered = sum(1 for r in self._delivery_log if r.status == MessageStatus.DELIVERED)
        return {
            "total_deliveries": total,
            "success_rate_pct": round(delivered / total * 100, 1),
            "dead_letter_count": len(self._dead_letter),
            "published_count": len([m for m in self._published if m.status != MessageStatus.DEDUPLICATED]),
            "deduplicated_count": len([m for m in self._published if m.status == MessageStatus.DEDUPLICATED]),
        }
