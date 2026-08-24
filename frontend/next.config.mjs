/** @type {import('next').NextConfig} */
const nextConfig = {
  env: {
    // The frontend talks ONLY to our backend — it never holds model keys and
    // never calls model APIs directly (Ch. 5 §5.5).
    NEXT_PUBLIC_BEANS_API: process.env.NEXT_PUBLIC_BEANS_API ?? "http://localhost:8000",
  },
};

export default nextConfig;
