# WhatsApp bot setup (Meta Cloud API, free for personal use)

You message a WhatsApp number -> your local RAG answers. Documents and models stay on your machine;
only the question/answer text passes through Meta.

## 1. Create the Meta app
1. Go to developers.facebook.com -> My Apps -> Create App -> type **Business**.
2. Add the **WhatsApp** product to the app.
3. WhatsApp -> **API Setup**:
   - Copy the **Phone number ID** (-> `WHATSAPP_PHONE_ID`)
   - Copy the temporary **access token** (-> `WHATSAPP_TOKEN`; valid 24h, see step 6)
   - Under "To", add **your own WhatsApp number** as a recipient and verify it with the code.
4. App settings -> Basic -> copy the **App Secret** (-> `WHATSAPP_APP_SECRET`).

## 2. Configure .env
```
cp .env.example .env     # then edit the values
```
`WHATSAPP_ALLOWED` = your number with country code, no plus (e.g. 919876543210). Only these numbers get answers.

## 3. Index your documents
Use the Streamlit UI or `POST /documents`.

## 4. Run the API
```
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

## 5. Expose it with a tunnel (new terminal)
```
cloudflared tunnel --url http://localhost:8000
```
(or `ngrok http 8000`). Copy the https URL it prints.

## 6. Connect the webhook
WhatsApp -> **Configuration** -> Webhook:
- Callback URL: `https://<your-tunnel>/whatsapp`
- Verify token: same value as `WHATSAPP_VERIFY_TOKEN`
- Click Verify and Save, then **subscribe to the `messages` field**.

## 7. Test
From your phone, message the Meta test number: "hello" -> you get the help text. Then ask a question.

Commands: `/docs`, `/reset`, `/help`.

## Notes
- The 24h token expires. For a permanent one: Business Settings -> System Users -> create one, assign the app, generate a token with `whatsapp_business_messaging` permission.
- Free quick tunnels change URL on restart; update the webhook URL each time (or use a named Cloudflare tunnel).
- Your computer, Ollama, the API, and the tunnel must all be running for the bot to answer.
- Replies can take 5-30 s on a local LLM. The webhook returns 200 to Meta immediately and sends the answer afterwards.
- Security: requests are rejected unless Meta's signature is valid, and numbers outside `WHATSAPP_ALLOWED` are ignored.
