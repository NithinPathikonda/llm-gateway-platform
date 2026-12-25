-- 004_prompts_and_evals.sql
-- Keys for eval runs, team ownership, one eval run at a time, and a demo prompt with test data.

-- A pinned key answers only with the requested model and never falls back. Eval runs use
-- one, so that every result belongs to the model it is reported under.
ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS pin_model BOOLEAN NOT NULL DEFAULT FALSE;

-- The judge login may change only the teams it created.
ALTER TABLE teams ADD COLUMN IF NOT EXISTS created_by TEXT NOT NULL DEFAULT 'admin';

-- Free models allow few requests per minute, so two runs would only slow each other down.
CREATE UNIQUE INDEX IF NOT EXISTS idx_eval_runs_one_active
    ON eval_runs ((TRUE))
    WHERE status IN ('queued', 'running');

INSERT INTO prompts (name) VALUES ('refund-classifier') ON CONFLICT (name) DO NOTHING;

INSERT INTO prompt_versions (prompt_id, version, template, variables)
SELECT id, 1,
'Decide what to do with this food delivery message. Answer refund, reject, review or other.

Message: {{message}}',
ARRAY['message']
FROM prompts WHERE name = 'refund-classifier'
ON CONFLICT (prompt_id, version) DO NOTHING;

INSERT INTO prompt_versions (prompt_id, version, template, variables)
SELECT id, 2,
'You sort customer messages for a food delivery company. Check the rules in this order and use the first one that fits:

1. other: the customer is not asking for money back.
2. reject: the order is more than 24 hours old, or the customer only changed their mind or disliked the taste.
3. review: the amount is more than 1000 rupees.
4. refund: food was missing, wrong, spoiled, spilled or never delivered.

Reply with exactly one word: other, reject, review or refund.

Message: {{message}}',
ARRAY['message']
FROM prompts WHERE name = 'refund-classifier'
ON CONFLICT (prompt_id, version) DO NOTHING;

-- Version 1 starts live, so the first promotion has a visible effect.
UPDATE prompts SET live_version = 1 WHERE name = 'refund-classifier' AND live_version IS NULL;

INSERT INTO datasets (name, description)
VALUES ('refund-messages', '20 made-up customer messages with the correct decision')
ON CONFLICT (name) DO NOTHING;

INSERT INTO dataset_items (dataset_id, input, expected)
SELECT d.id, jsonb_build_object('message', item.message), item.expected
FROM datasets d
CROSS JOIN (VALUES
    ('My paneer roll never arrived. I ordered it an hour ago and paid Rs 180. Please refund me.', 'refund'),
    ('I got a chicken biryani instead of the veg biryani I ordered 30 minutes ago. Rs 320 back please.', 'refund'),
    ('The dal I received today smells sour and is spoiled. It cost Rs 210. I want my money back.', 'refund'),
    ('Half an hour ago my soup came fully spilled in the bag. Refund my Rs 150.', 'refund'),
    ('Two of the four naans are missing from the order that came just now. Refund Rs 90.', 'refund'),
    ('Bhai abhi order aaya, dahi kharab hai. Rs 60 wapas kar do.', 'refund'),
    ('Three days ago my order was missing a dessert worth Rs 120. Refund it now.', 'reject'),
    ('I ordered last week and the pizza was cold and wrong. Give me Rs 400 back.', 'reject'),
    ('The pasta came on time but I do not like the taste. Refund Rs 350.', 'reject'),
    ('I changed my mind after the burger was delivered today. I want my Rs 200 back.', 'reject'),
    ('Do din pehle ka order galat tha, Rs 250 refund chahiye.', 'reject'),
    ('My party order from an hour ago never arrived. I paid Rs 4500 and want it all back.', 'review'),
    ('Tonight the whole family meal of Rs 1850 was spoiled. Please refund.', 'review'),
    ('We received the wrong cake 20 minutes ago. It cost Rs 1200. Refund please.', 'review'),
    ('Aaj ka Rs 2300 wala order aaya hi nahi. Paisa wapas chahiye.', 'review'),
    ('Do you have any Jain options near Indiranagar?', 'other'),
    ('How do I change my delivery address for the next order?', 'other'),
    ('The rider was very polite today, please thank him.', 'other'),
    ('My coupon code is not working on the payment page.', 'other'),
    ('Mera order kitni der mein aayega?', 'other')
) AS item(message, expected)
WHERE d.name = 'refund-messages'
  AND NOT EXISTS (SELECT 1 FROM dataset_items i WHERE i.dataset_id = d.id);
