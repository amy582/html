const searchForm = document.querySelector("#searchForm");
const searchInput = document.querySelector("#searchInput");
const articleCards = [
  ...document.querySelectorAll(".article-card")
];
const hotTags = [
  ...document.querySelectorAll(".hot-tag")
];

const emptyMessage = document.querySelector("#emptyMessage");
const resetFilter = document.querySelector("#resetFilter");

function filterArticles() {
  const keyword = searchInput.value.trim().toLowerCase();
  let visibleCount = 0;

  articleCards.forEach((card) => {
    const content = (
      card.innerText + " " + card.dataset.keywords
    ).toLowerCase();

    const visible = content.includes(keyword);
    card.hidden = !visible;

    if (visible) visibleCount++;
  });

  emptyMessage.hidden = visibleCount !== 0;
  resetFilter.hidden = keyword === "";
}

searchForm.addEventListener("submit", (event) => {
  event.preventDefault();
  filterArticles();

  document.querySelector("#articles").scrollIntoView({
    behavior: "smooth"
  });
});

searchInput.addEventListener("input", filterArticles);

hotTags.forEach((tag) => {
  tag.addEventListener("click", () => {
    searchInput.value = tag.dataset.keyword;
    filterArticles();

    document.querySelector("#articles").scrollIntoView({
      behavior: "smooth"
    });
  });
});

resetFilter.addEventListener("click", () => {
  searchInput.value = "";
  filterArticles();
});

filterArticles();
