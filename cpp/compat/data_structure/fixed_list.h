// MSVC / Clang / GCC 共通 STL 互換 & 容量境界保護版 fixed_list.h
// - arr.begin()/end() の代わりに arr.data() を使用し MSVC T* イテレータ互換を確保
// - push_back / insert / resize / operator[] / pop_back 全操作に厳密な capacity 境界ガードを入れ、
//   Anger 等による大量カード増殖時の stack smashing (バッファオーバーラン) を物理的に根絶する

#ifndef STS_LIGHTSPEED_FIXEDLIST_H
#define STS_LIGHTSPEED_FIXEDLIST_H

#include <array>
#include <initializer_list>
#include <utility>

namespace sts {

    template<typename T, int capacity>
    class fixed_list {
    private:
        int list_size = 0;
        std::array<T, capacity> arr{};

    public:
        typedef T* iterator;
        typedef const T* const_iterator;

        fixed_list() = default;
        fixed_list(const fixed_list &rhs) = default;
        fixed_list(int size) noexcept
            : list_size(size < 0 ? 0 : (size > capacity ? capacity : size)) {}

        fixed_list(std::initializer_list<T> l) {
            for (auto x : l) {
                if (list_size >= capacity) break;
                arr[list_size++] = x;
            }
        }

        int size() const {
            return list_size;
        }

        iterator begin() {
            return arr.data();
        }

        const_iterator begin() const {
            return arr.data();
        }

        iterator end() {
            return arr.data() + list_size;
        }

        const_iterator end() const {
            return arr.data() + list_size;
        }

        T& operator[](int idx) {
            const int safeIdx = (idx < 0) ? 0 : ((idx >= capacity) ? (capacity - 1) : idx);
            return arr[safeIdx];
        }

        const T& operator[](int idx) const {
            const int safeIdx = (idx < 0) ? 0 : ((idx >= capacity) ? (capacity - 1) : idx);
            return arr[safeIdx];
        }

        T& front() {
            return arr[0];
        }

        const T& front() const {
            return arr[0];
        }

        T& back() {
            return arr[list_size > 0 ? (list_size - 1) : 0];
        }

        const T& back() const {
            return arr[list_size > 0 ? (list_size - 1) : 0];
        }

        T pop_back() noexcept {
            if (list_size <= 0) return arr[0];
            return arr[--list_size];
        }

        void insert(int idx, T t) {
            if (idx < 0) idx = 0;
            if (list_size >= capacity) {
                if (idx < capacity) {
                    arr[idx] = std::move(t);
                }
                return;
            }
            if (idx > list_size) idx = list_size;
            for (int i = list_size; i > idx; --i) {
                arr[i] = arr[i - 1];
            }
            arr[idx] = std::move(t);
            ++list_size;
        }

        void insert(iterator it, T t) {
            const int idx = static_cast<int>(it - arr.data());
            insert(idx, std::move(t));
        }

        void push_back(T t) {
            if (list_size < capacity) {
                arr[list_size++] = std::move(t);
            }
        }

        void remove(int idx) {
            if (idx < 0 || idx >= list_size) return;
            while (idx + 1 < list_size) {
                arr[idx] = arr[idx + 1];
                ++idx;
            }
            --list_size;
        }

        void erase(iterator it) {
            const int idx = static_cast<int>(it - arr.data());
            remove(idx);
        }

        void remove_back() {
            if (list_size > 0) {
                --list_size;
            }
        }

        [[nodiscard]] bool empty() const {
            return list_size == 0;
        }

        void clear() {
            list_size = 0;
        }

        void resize(int size) {
            list_size = (size < 0) ? 0 : ((size > capacity) ? capacity : size);
        }
    };

}  // namespace sts

#endif // STS_LIGHTSPEED_FIXEDLIST_H
