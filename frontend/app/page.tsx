import ChatWindow from "../components/ChatWindow";

export default function Home() {
  return (
    <main className="shell">
      <div className="header">
        <h1>☕ Beans</h1>
        <span>Sunrise Coffee Roasters — orders, coffee, subscriptions</span>
      </div>
      <ChatWindow />
    </main>
  );
}
