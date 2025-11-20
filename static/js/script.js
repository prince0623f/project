document.getElementById("fileInput").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;

  const formData = new FormData();
  formData.append("file", file);

  predLabel.textContent = "Loading... ⏳";

  const res = await fetch("http://127.0.0.1:5000/predict", {
      method: "POST",
      body: formData,
  });

  const data = await res.json();

  predLabel.textContent = `${data.class} (${data.confidence}%)`;
});

