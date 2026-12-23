# Put it online for free

Streamlit Community Cloud hosts public apps from a public GitHub repo at no cost.

1. Push this repo to GitHub and make sure it is public.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Choose **Create app**, then pick this repo, branch `main`, and file `app.py`.
4. Open **Advanced settings** and choose Python **3.13**.
5. Press **Deploy**. The first build takes a few minutes.
6. Put the app's link at the top of the README and in the repo's "About" box.

Free apps go to sleep when nobody visits. The next visitor presses a button to wake it.

Don't add your own LLM key to the hosted app: every visitor would spend your quota.
The app works without one, and visitors can paste their own.
