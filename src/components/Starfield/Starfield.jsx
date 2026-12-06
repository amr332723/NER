import { useEffect, useRef } from "react";

const COLORS = ["#f0dfa0", "#c9a661"];
const FRAME_INTERVAL = 1000 / 30;
const MAX_DPR = 1.5;

function createStars(count, width, height) {
  const stars = new Array(count);
  for (let i = 0; i < count; i += 1) {
    stars[i] = {
      x: Math.random() * width,
      y: Math.random() * height,
      radius: 0.65 + Math.random() * 1.15,
      vx: (Math.random() - 0.5) * 6,
      vy: -(4 + Math.random() * 10),
      baseAlpha: 0.2 + Math.random() * 0.55,
      twinkleSpeed: 0.8 + Math.random() * 1.8,
      phase: Math.random() * Math.PI * 2,
      color: COLORS[i % COLORS.length],
    };
  }
  return stars;
}

export default function Starfield() {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;

    const ctx = canvas.getContext("2d");
    if (!ctx) return undefined;

    const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    let width = 0;
    let height = 0;
    let stars = [];
    let rafId = null;
    let lastFrameTime = 0;
    let elapsed = 0;
    let isIntersecting = true;
    let isTabHidden = document.hidden;
    let reducedMotion = motionQuery.matches;
    let disposed = false;

    function drawFrame(dt, timeSec) {
      if (!width || !height) return;
      ctx.clearRect(0, 0, width, height);

      for (let i = 0; i < stars.length; i += 1) {
        const star = stars[i];
        if (dt > 0) {
          star.x += star.vx * dt;
          star.y += star.vy * dt;
          if (star.y < -4) star.y = height + 4;
          if (star.x < -4) star.x = width + 4;
          else if (star.x > width + 4) star.x = -4;
        }

        const twinkle =
          0.6 + 0.4 * Math.sin(timeSec * star.twinkleSpeed + star.phase);
        ctx.globalAlpha = star.baseAlpha * twinkle;
        ctx.fillStyle = star.color;
        ctx.beginPath();
        ctx.arc(star.x, star.y, star.radius, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
    }

    function updateSize() {
      const rect = canvas.getBoundingClientRect();
      const nextWidth = Math.max(1, Math.round(rect.width));
      const nextHeight = Math.max(1, Math.round(rect.height));
      const dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);

      canvas.width = Math.round(nextWidth * dpr);
      canvas.height = Math.round(nextHeight * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const targetCount = window.innerWidth < 640 ? 28 : 48;
      if (stars.length !== targetCount || width === 0 || height === 0) {
        stars = createStars(targetCount, nextWidth, nextHeight);
      } else {
        const scaleX = nextWidth / width;
        const scaleY = nextHeight / height;
        for (let i = 0; i < stars.length; i += 1) {
          stars[i].x *= scaleX;
          stars[i].y *= scaleY;
        }
      }

      width = nextWidth;
      height = nextHeight;
      drawFrame(0, elapsed);
    }

    function stopLoop() {
      if (rafId !== null) {
        window.cancelAnimationFrame(rafId);
        rafId = null;
      }
    }

    function tick(now) {
      if (disposed || !isIntersecting || isTabHidden || reducedMotion) {
        rafId = null;
        return;
      }

      rafId = window.requestAnimationFrame(tick);
      if (now - lastFrameTime < FRAME_INTERVAL) return;

      const dt = lastFrameTime
        ? Math.min((now - lastFrameTime) / 1000, 0.1)
        : 0;
      lastFrameTime = now;
      elapsed += dt;
      drawFrame(dt, elapsed);
    }

    function syncPlayback() {
      const shouldRun =
        !disposed && isIntersecting && !isTabHidden && !reducedMotion;
      if (shouldRun) {
        if (rafId === null) {
          lastFrameTime = performance.now();
          rafId = window.requestAnimationFrame(tick);
        }
      } else {
        stopLoop();
        if (reducedMotion) {
          drawFrame(0, elapsed);
        }
      }
    }

    function handleVisibility() {
      isTabHidden = document.hidden;
      syncPlayback();
    }

    function handleMotionChange(e) {
      reducedMotion = e.matches;
      syncPlayback();
    }

    updateSize();

    const resizeObserver = new ResizeObserver(updateSize);
    resizeObserver.observe(canvas);

    const intersectionObserver = new IntersectionObserver(
      (entries) => {
        if (!entries.length) return;
        isIntersecting = entries[0].isIntersecting;
        syncPlayback();
      },
      { threshold: 0 },
    );
    intersectionObserver.observe(canvas);

    document.addEventListener("visibilitychange", handleVisibility);
    if (motionQuery.addEventListener) {
      motionQuery.addEventListener("change", handleMotionChange);
    } else {
      motionQuery.addListener(handleMotionChange);
    }

    syncPlayback();

    return () => {
      disposed = true;
      stopLoop();
      resizeObserver.disconnect();
      intersectionObserver.disconnect();
      document.removeEventListener("visibilitychange", handleVisibility);
      if (motionQuery.removeEventListener) {
        motionQuery.removeEventListener("change", handleMotionChange);
      } else {
        motionQuery.removeListener(handleMotionChange);
      }
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 z-0 h-full w-full"
    />
  );
}
